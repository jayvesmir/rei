#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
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
#include "rei/crypto/hash.hpp"
#include "rei/gpu/tests/gate.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/mp4.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::tests {
    namespace {
        using demuxer = media::basic_demuxer<media::mp4>;

        class media_video : public testing::Test {
          private:
            struct log {
                std::mutex mutex;
                std::vector<std::string> messages;
                std::vector<std::string> trace;
            };

            std::shared_ptr<media_video::log> m_log{std::make_shared<media_video::log>()};
            std::optional<gpu::vk::instance> m_instance;
            std::optional<gpu::vk::device> m_device;
            bool m_decodes{};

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
                    .trace = true,
                    .on_message = [log = m_log](const gpu::vk::message& message) -> void {
                        const auto lock = std::scoped_lock{log->mutex};

                        if (message.severity == gpu::vk::severity::trace) {
                            log->trace.emplace_back(message.text);
                        } else if (message.severity >= gpu::vk::severity::warning) {
                            log->messages.push_back(std::format("{}: {}", message.id, message.text));
                        }
                    },
                });
                if (!instance && unavailable(instance.error())) {
                    GTEST_SKIP() << instance.error();
                }
                ASSERT_TRUE(instance) << instance.error();

                auto device = gpu::vk::device::make(*instance, {.video_decode = true, .name = "video"});
                if (!device && unavailable(device.error())) {
                    GTEST_SKIP() << device.error();
                }
                ASSERT_TRUE(device) << device.error();

                m_decodes = device->video_decode_queue() &&
                            device->has_extension(VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME);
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
            [[nodiscard]] auto decodes() const -> bool { return m_decodes; }

            [[nodiscard]] auto take_trace() -> std::vector<std::string> {
                const auto lock = std::scoped_lock{m_log->mutex};
                return std::exchange(m_log->trace, {});
            }
        };

        auto planar(const media::frame& frame) -> std::vector<std::byte> {
            const auto& info = frame.info();
            const auto wide = info.format != media::frame_format::nv12;
            const auto shift = info.format == media::frame_format::p010 ? 6U : 4U;
            const auto sample = [&](media::frame_plane plane, std::size_t row,
                                    std::size_t index) -> std::uint32_t {
                const auto bytes = plane.data.subspan(row * plane.stride);
                if (!wide) {
                    return std::to_integer<std::uint32_t>(bytes[index]);
                }

                const auto value = std::to_integer<std::uint32_t>(bytes[index * 2]) |
                                   (std::to_integer<std::uint32_t>(bytes[(index * 2) + 1]) << 8);
                return value >> shift;
            };

            auto out = std::vector<std::byte>{};
            const auto put = [&](std::uint32_t value) -> void {
                out.push_back(static_cast<std::byte>(value & 0xff));
                if (wide) {
                    out.push_back(static_cast<std::byte>(value >> 8));
                }
            };

            for (auto row = 0uz; row < info.height; row++) {
                for (auto column = 0uz; column < info.width; column++) {
                    put(sample(frame.luma(), row, column));
                }
            }
            for (const auto component : {0uz, 1uz}) {
                for (auto row = 0uz; row < (info.height + 1) / 2; row++) {
                    for (auto column = 0uz; column < (info.width + 1) / 2; column++) {
                        put(sample(frame.chroma(), row, (column * 2) + component));
                    }
                }
            }

            return out;
        }

        auto md5(std::span<const std::byte> bytes) -> std::string {
            const auto digest = crypto::hash<crypto::hash_function::md5>(bytes);
            EXPECT_TRUE(digest) << digest.error();
            if (!digest) {
                return {};
            }

            return *digest | std::views::transform([](std::byte part) -> std::string {
                return std::format("{:02x}", std::to_integer<std::uint32_t>(part));
            }) | std::views::join |
                   std::ranges::to<std::string>();
        }

        auto expected_checksums(std::string_view name) -> std::vector<std::string> {
            auto lines = std::ifstream{fixture(std::string{name} + ".framemd5")};
            auto sums = std::vector<std::string>{};
            for (auto line = std::string{}; std::getline(lines, line);) {
                if (line.starts_with("0,")) {
                    sums.push_back(line.substr(line.find_last_of(' ') + 1));
                }
            }

            return sums;
        }

        auto packets_of(std::string_view name) -> std::pair<media::video_stream, std::vector<media::packet>> {
            auto opened = demuxer::open(fixture(std::string{name} + ".mp4"));
            EXPECT_TRUE(opened) << opened.error();
            if (!opened) {
                return {};
            }

            auto packets = std::vector<media::packet>{};
            while (true) {
                auto packet = opened->read();
                EXPECT_TRUE(packet) << packet.error();
                if (!packet || !*packet) {
                    return {opened->video(), std::move(packets)};
                }

                packets.push_back(std::move(**packet));
            }
        }
    } // namespace

    TEST_F(media_video, decodes_every_av1_fixture_to_its_checksums) {
        if (!decodes()) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        for (const std::string_view name : {"av1_8bit", "av1_10bit", "av1_odd", "av1_tools"}) {
            const auto [stream, packets] = packets_of(name);
            ASSERT_FALSE(packets.empty()) << name;

            auto decoder = media::vk::video_decoder::make(device(), stream);
            ASSERT_TRUE(decoder) << name << ": " << decoder.error();

            auto sums = std::vector<std::string>{};
            for (const auto& packet : packets) {
                const auto frames = decoder->decode(packet);
                ASSERT_TRUE(frames) << name << " at " << packet.time << ": " << frames.error();
                for (const auto& frame : *frames) {
                    EXPECT_EQ(frame.time(), packet.time) << name;
                    EXPECT_EQ(frame.duration(), packet.duration) << name;

                    const auto planes = media::vk::read(device(), frame);
                    ASSERT_TRUE(planes) << name << " at " << packet.time << ": " << planes.error();
                    EXPECT_EQ(planes->time(), packet.time) << name;
                    sums.push_back(md5(planar(*planes)));
                }
            }

            const auto expected = expected_checksums(name);
            ASSERT_FALSE(expected.empty()) << name;
            EXPECT_EQ(sums, expected) << name;

            const auto trace = take_trace();
            EXPECT_FALSE(std::ranges::any_of(
                trace, [](std::string_view line) -> bool { return line.starts_with("hand over"); }))
                << name << ": a picture goes between the queues without a hidden submit";
            EXPECT_TRUE(std::ranges::any_of(trace, [](std::string_view line) -> bool {
                return line.starts_with("submit decode") && line.contains("claims") &&
                       line.contains("releases");
            })) << name;
        }
    }

    TEST_F(media_video, frames_held_unread_keep_their_pictures_and_a_frame_shown_again_is_a_second_handle) {
        if (!decodes()) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto [stream, packets] = packets_of("av1_8bit");
        auto front = media::av1::decoder::make(stream);
        ASSERT_TRUE(front) << front.error();

        auto repeated = std::optional<std::pair<std::size_t, std::uint32_t>>{};
        for (auto i = 0uz; i < packets.size() && !repeated; i++) {
            const auto pictures = front->decode(packets[i]);
            ASSERT_TRUE(pictures) << pictures.error();
            for (const auto& picture : *pictures) {
                const auto refreshed = picture.decode ? picture.decode->info.refresh_frame_flags : 0U;
                if (picture.shown && refreshed != 0 &&
                    picture.decode->info.frame_type != STD_VIDEO_AV1_FRAME_TYPE_KEY) {
                    repeated = std::pair{i, static_cast<std::uint32_t>(std::countr_zero(refreshed))};
                }
            }
        }
        ASSERT_TRUE(repeated) << "no shown inter frame is kept as a reference";

        const auto [after, entry] = *repeated;
        const auto again = media::packet{
            .data = {std::byte{0x1a}, std::byte{0x01}, static_cast<std::byte>(0x88 | (entry << 4))},
            .time = packets[after].time,
        };

        auto decoder = media::vk::video_decoder::make(device(), stream);
        ASSERT_TRUE(decoder) << decoder.error();

        auto expected = expected_checksums("av1_8bit");
        auto held = std::vector<media::vk::frame>{};
        auto shown_again = 0uz;
        for (auto i = 0uz; i < packets.size(); i++) {
            auto frames = decoder->decode(packets[i]);
            ASSERT_TRUE(frames) << frames.error();
            held.append_range(*std::move(frames));

            if (i == after) {
                auto repeat = decoder->decode(again);
                ASSERT_TRUE(repeat) << repeat.error();
                ASSERT_EQ(repeat->size(), 1U);
                shown_again = held.size();
                expected.insert(expected.begin() + static_cast<std::ptrdiff_t>(shown_again),
                                expected[shown_again - 1]);
                held.append_range(*std::move(repeat));
            }
        }
        ASSERT_EQ(held.size(), expected.size());

        for (auto later = 0uz; later < held.size(); later++) {
            for (auto earlier = 0uz; earlier < later; earlier++) {
                const auto shared = held[earlier].image().handle() == held[later].image().handle();
                EXPECT_EQ(shared, later == shown_again && earlier == shown_again - 1)
                    << "frames " << earlier << " and " << later;
            }
        }
        EXPECT_EQ(held[shown_again].ticket().value, held[shown_again - 1].ticket().value);

        for (auto i = held.size(); i > 0; i--) {
            const auto planes = media::vk::read(device(), held[i - 1]);
            ASSERT_TRUE(planes) << planes.error();
            EXPECT_EQ(md5(planar(*planes)), expected[i - 1]) << "frame " << i - 1 << ", read last to first";
        }
    }

    TEST_F(media_video,
           frames_outlive_a_reset_a_new_session_and_their_decoder_destroyed_with_decodes_running) {
        if (!decodes()) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto [stream, packets] = packets_of("av1_8bit");
        const auto deeper = packets_of("av1_10bit");
        const auto expected = expected_checksums("av1_8bit");
        const auto deeper_expected = expected_checksums("av1_10bit");

        auto kept = std::vector<std::pair<media::vk::frame, std::string>>{};
        {
            auto decoder = media::vk::video_decoder::make(device(), stream);
            ASSERT_TRUE(decoder) << decoder.error();

            const auto keep = [&](const media::packet& packet, std::string_view sum) -> void {
                auto frames = decoder->decode(packet);
                ASSERT_TRUE(frames) << frames.error();
                ASSERT_EQ(frames->size(), 1U);
                kept.emplace_back(std::move(frames->front()), sum);
            };

            for (auto i = 0uz; i < 3; i++) {
                keep(packets[i], expected[i]);
            }

            decoder->reset();
            const auto dropped = decoder->decode(packets[9]);
            ASSERT_TRUE(dropped) << dropped.error();
            EXPECT_TRUE(dropped->empty()) << "after a reset, decoding starts at a key frame";
            keep(packets[8], expected[8]);
            keep(packets[9], expected[9]);

            for (auto i = 0uz; i < 4; i++) {
                keep(deeper.second[i], deeper_expected[i]);
            }
            EXPECT_EQ(kept.back().first.info().format, media::frame_format::p010)
                << "a 10-bit sequence after an 8-bit one gets a session of its own";
        }

        for (const auto& [frame, sum] : kept) {
            const auto planes = media::vk::read(device(), frame);
            ASSERT_TRUE(planes) << planes.error();
            EXPECT_EQ(md5(planar(*planes)), sum);
        }
    }

    TEST_F(media_video, a_damaged_packet_is_an_error_and_decoding_resumes_at_the_next_key_frame) {
        if (!decodes()) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto [stream, packets] = packets_of("av1_8bit");
        const auto expected = expected_checksums("av1_8bit");
        auto decoder = media::vk::video_decoder::make(device(), stream);
        ASSERT_TRUE(decoder) << decoder.error();

        const auto sum = [&](const media::vk::frame& frame) -> std::string {
            const auto planes = media::vk::read(device(), frame);
            EXPECT_TRUE(planes) << planes.error();
            return planes ? md5(planar(*planes)) : std::string{};
        };

        for (auto i = 0uz; i < 2; i++) {
            const auto frames = decoder->decode(packets[i]);
            ASSERT_TRUE(frames) << frames.error();
            ASSERT_EQ(frames->size(), 1U);
            EXPECT_EQ(sum(frames->front()), expected[i]);
        }

        auto cut = packets[2];
        cut.data.resize(cut.data.size() / 2);
        EXPECT_TRUE(has_error(decoder->decode(cut), media::error_code::truncated));

        for (auto i = 3uz; i < 8; i++) {
            const auto frames = decoder->decode(packets[i]);
            ASSERT_TRUE(frames) << frames.error();
            EXPECT_TRUE(frames->empty()) << "packet " << i << " comes before the next key frame";
        }
        for (auto i = 8uz; i < 10; i++) {
            const auto frames = decoder->decode(packets[i]);
            ASSERT_TRUE(frames) << frames.error();
            ASSERT_EQ(frames->size(), 1U);
            EXPECT_EQ(sum(frames->front()), expected[i]);
        }
    }

    TEST_F(media_video, decode_waits_for_the_oldest_decode_only_while_four_are_running) {
        if (!decodes()) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto [stream, packets] = packets_of("av1_8bit");
        auto decoder = media::vk::video_decoder::make(device(), stream);
        ASSERT_TRUE(decoder) << decoder.error();

        auto running = std::vector<gpu::vk::ticket>{};
        {
            auto held = gpu::tests::gate{device(), *device().video_decode_queue()};
            for (auto i = 0uz; i < 6; i++) {
                const auto frames = decoder->decode(packets[i]);
                ASSERT_TRUE(frames) << frames.error();
                ASSERT_EQ(frames->size(), 1U);
                if (!std::ranges::contains(running, frames->front().ticket().value,
                                           &gpu::vk::ticket::value)) {
                    running.push_back(frames->front().ticket());
                }
            }
            ASSERT_EQ(running.size(), 4U)
                << "packets 3 and 5 show pictures decoded before and submit nothing";
            for (const auto& ticket : running) {
                EXPECT_FALSE(device().done(ticket)) << "the gate holds the video decode queue";
            }

            auto opener = std::thread{[&] -> void {
                std::this_thread::sleep_for(std::chrono::milliseconds{300});
                held.open();
            }};
            const auto fifth = decoder->decode(packets[6]);
            const auto waited = device().done(running.front());
            opener.join();

            ASSERT_TRUE(fifth) << fifth.error();
            EXPECT_TRUE(waited) << "the fifth decode returns only once the oldest is done";
            ASSERT_TRUE(device().wait_idle());
        }
    }

    TEST_F(media_video, what_a_device_cant_decode_is_refused_by_name_before_anything_is_made) {
        const auto [stream, packets] = packets_of("av1_8bit");
        const auto plain = gpu::vk::device::make(instance(), {.name = "plain"});
        ASSERT_TRUE(plain) << plain.error();
        EXPECT_TRUE(has_error(media::vk::video_decoder::supports(*plain, stream),
                              media::error_code::not_supported, "was made without a video decode queue"));
        EXPECT_TRUE(has_error(media::vk::video_decoder::make(*plain, stream),
                              media::error_code::not_supported, "was made without a video decode queue"));

        auto foreign = stream;
        foreign.codec = "h264";
        EXPECT_TRUE(has_error(media::vk::video_decoder::make(device(), foreign),
                              media::error_code::unknown_format, "av1"));

        if (!decodes()) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        EXPECT_TRUE(media::vk::video_decoder::supports(device(), stream));

        const auto deep = media::video_stream{
            .codec = "av1",
            .frames = {.width = 176, .height = 144, .format = media::frame_format::p012},
        };
        EXPECT_TRUE(has_error(media::vk::video_decoder::supports(device(), deep),
                              media::error_code::not_supported, "has no decoder for av1 at 12 bits"));

        const auto huge = media::video_stream{.codec = "av1", .frames = {.width = 16384, .height = 8704}};
        EXPECT_TRUE(has_error(media::vk::video_decoder::make(device(), huge),
                              media::error_code::not_supported,
                              "and the stream's frames are up to 16384x8704"));
    }
} // namespace rei::media::tests
