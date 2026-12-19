#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <initializer_list>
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
#include <variant>
#include <vector>

#include <vulkan/vulkan_core.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/crypto/hash.hpp"
#include "rei/gpu/tests/gate.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/media/audio.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/backend/vk/session.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/clips.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"
#include "rei/media/video/av1.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/matroska.hpp"
#include "rei/media/video/mp4.hpp"
#include "rei/media/vk/file.hpp"
#include "rei/media/vk/texture.hpp"
#include "rei/media/vk/video.hpp"

namespace rei::media::tests {
    namespace {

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
            [[nodiscard]] auto decodes(std::string_view clip) const -> bool {
                auto file = std::string{clip};
                if (clip == "av1") {
                    file = "av1_8bit";
                } else if (clip == "h264") {
                    file = "h264_bframes";
                } else if (clip == "h265") {
                    file = "h265_fragmented";
                }

                return media::vk::video_decoder::supports(*m_device, read_clip(file + ".mp4").video)
                    .has_value();
            }
            [[nodiscard]] auto has_sessions(std::string_view codec) const -> bool {
                auto extension = std::string_view{VK_KHR_VIDEO_DECODE_AV1_EXTENSION_NAME};
                if (codec == "h264") {
                    extension = VK_KHR_VIDEO_DECODE_H264_EXTENSION_NAME;
                } else if (codec == "h265") {
                    extension = VK_KHR_VIDEO_DECODE_H265_EXTENSION_NAME;
                }

                return m_device->video_decode_queue() && m_device->has_extension(extension);
            }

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

        auto stored_pixel(media::orientation orientation, std::uint32_t across, std::uint32_t down,
                          std::uint32_t width, std::uint32_t height)
            -> std::pair<std::uint32_t, std::uint32_t> {
            switch (orientation) {
            case media::orientation::upright:
                return {across, down};
            case media::orientation::mirrored:
                return {width - 1 - across, down};
            case media::orientation::rotated_180:
                return {width - 1 - across, height - 1 - down};
            case media::orientation::flipped:
                return {across, height - 1 - down};
            case media::orientation::transposed:
                return {down, across};
            case media::orientation::rotated_90:
                return {down, height - 1 - across};
            case media::orientation::transversed:
                return {width - 1 - down, height - 1 - across};
            case media::orientation::rotated_270:
                return {width - 1 - down, across};
            }

            return {across, down};
        }

        constexpr auto fixtures = std::to_array<std::string_view>({
            "av1_8bit",
            "av1_10bit",
            "av1_odd",
            "av1_tools",
            "h264_bframes",
            "h264_tools",
            "h264_open",
            "h264_cropped",
            "h265_10bit",
            "h265_tools",
        });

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

        auto walk_and_seek(const gpu::vk::device& device, std::string_view file,
                           const std::vector<std::string>& expected) -> void {
            SCOPED_TRACE(file);
            auto opened = media::vk::video::open(device, fixture(file));
            ASSERT_TRUE(opened) << opened.error();
            auto& clip = *opened;
            const auto time_base = clip.stream().time_base;

            const auto sum = [&](const media::vk::frame& frame) -> std::string {
                const auto planes = media::vk::read(device, frame);
                EXPECT_TRUE(planes) << planes.error();
                return planes ? md5(planar(*planes)) : std::string{};
            };
            const auto next = [&] -> std::optional<media::vk::frame> {
                auto frame = clip.next();
                EXPECT_TRUE(frame) << frame.error();
                return frame ? *std::move(frame) : std::nullopt;
            };

            auto sums = std::vector<std::string>{};
            auto times = std::vector<std::pair<media::ticks, std::optional<media::ticks>>>{};
            while (const auto frame = next()) {
                sums.push_back(sum(*frame));
                times.emplace_back(frame->time(), frame->duration());
            }
            ASSERT_FALSE(expected.empty());
            EXPECT_EQ(sums, expected);
            EXPECT_FALSE(next()) << "the end stays the end";
            ASSERT_EQ(times.size(), expected.size());

            auto held = std::optional<media::vk::frame>{};
            for (auto i = 0uz; i < times.size(); i++) {
                const auto [time, duration] = times[i];
                const auto last = i + 1 == times.size();
                const auto until =
                    last
                        ? duration.transform([&](media::ticks ticks) -> media::ticks { return time + ticks; })
                        : std::optional{times[i + 1].first};
                const auto moments = until ? std::to_array({time, time + ((*until - time) / 2), *until - 1})
                                           : std::to_array({time, time + 1, time + 1000});
                for (const auto moment : moments) {
                    ASSERT_TRUE(clip.seek(time_base.to_duration(moment)));
                    const auto frame = next();
                    ASSERT_TRUE(frame) << "nothing after a seek to " << moment;
                    EXPECT_EQ(frame->time(), time) << "a seek to " << moment;
                    EXPECT_EQ(sum(*frame), expected[i]) << "a seek to " << moment;
                    held = *frame;
                }
            }

            ASSERT_TRUE(clip.seek(time_base.to_duration(times.front().first) - std::chrono::seconds{1}));
            const auto first = next();
            ASSERT_TRUE(first);
            EXPECT_EQ(first->time(), times.front().first) << "before the first frame comes the first";

            const auto [last, last_duration] = times.back();
            if (last_duration) {
                ASSERT_TRUE(clip.seek(time_base.to_duration(last + *last_duration)));
                EXPECT_FALSE(next()) << "past the last frame's end nothing is on screen";
            }
            EXPECT_EQ(sum(*held), expected.back()) << "a frame held across seeks keeps its picture";
        }

        template <typename CodecType>
        auto check_slots(const typename media::vk::detail::vulkan_codec<CodecType>::picture& kept,
                         const typename media::vk::detail::vulkan_codec<CodecType>::picture& dropped)
            -> void {
            namespace detail = media::vk::detail;
            const auto codec_slot = typename detail::vulkan_codec<CodecType>::slot{};
            const auto extent = VkExtent2D{.width = 64, .height = 64};
            const auto step =
                [&](std::uint8_t slot, const typename detail::vulkan_codec<CodecType>::picture& codec,
                    std::initializer_list<std::uint8_t> references) -> detail::decode_step<CodecType> {
                return {
                    .output = nullptr,
                    .slot = slot,
                    .extent = extent,
                    .setup = codec_slot,
                    .references =
                        references |
                        std::views::transform([&](std::uint8_t used) -> detail::reference<CodecType> {
                            return {.slot = used, .codec = codec_slot};
                        }) |
                        std::ranges::to<std::vector>(),
                    .codec = codec,
                };
            };
            const auto settle = [&](std::span<const std::optional<VkExtent2D>> active,
                                    std::initializer_list<detail::decode_step<CodecType>> steps)
                -> std::expected<std::vector<std::optional<VkExtent2D>>, rei::error> {
                return detail::slots_after<CodecType>(active, std::span{steps.begin(), steps.size()}, extent,
                                                      extent);
            };

            const auto empty = std::vector<std::optional<VkExtent2D>>(4);
            const auto settled =
                settle(empty, {step(0, kept, {}), step(1, dropped, {0}), step(2, kept, {0})});
            ASSERT_TRUE(settled) << settled.error();
            EXPECT_EQ(std::ranges::count_if(*settled, has_value), 2);
            EXPECT_FALSE((*settled)[1]) << "a picture decoded without reference setup leaves its slot empty";

            EXPECT_TRUE(has_error(settle(*settled, {step(3, kept, {1})}), media::error_code::invalid_data,
                                  "refers to reference slot 1, which holds no reference picture"));
            EXPECT_TRUE(
                has_error(settle(*settled, {step(3, kept, {0}), step(0, dropped, {}), step(1, kept, {0})}),
                          media::error_code::invalid_data,
                          "refers to reference slot 0, which holds no reference picture"))
                << "a non-reference picture empties the slot it goes into, for the steps after it too";
            EXPECT_TRUE(has_error(settle(empty, {step(0, kept, {0})}), media::error_code::invalid_data,
                                  "refers to reference slot 0"));
            EXPECT_TRUE(has_error(settle(empty, {step(4, kept, {})}), media::error_code::invalid_data,
                                  "goes into reference slot 4, and the session has 4"));
        }
    } // namespace

    TEST_F(media_video, decodes_every_fixture_to_its_checksums_in_presentation_order) {
        auto decoded = 0uz;
        for (const std::string_view name : fixtures) {
            if (!decodes(name)) {
                continue;
            }

            const auto [stream, packets] = read_clip(std::string{name} + ".mp4");
            ASSERT_FALSE(packets.empty()) << name;

            auto decoder = media::vk::video_decoder::make(device(), stream);
            ASSERT_TRUE(decoder) << name << ": " << decoder.error();

            auto sums = std::vector<std::string>{};
            auto times = std::vector<std::pair<media::ticks, std::optional<media::ticks>>>{};
            const auto take = [&](const std::vector<media::vk::frame>& frames) -> void {
                for (const auto& frame : frames) {
                    times.emplace_back(frame.time(), frame.duration());
                    const auto planes = media::vk::read(device(), frame);
                    ASSERT_TRUE(planes) << name << " at " << frame.time() << ": " << planes.error();
                    EXPECT_EQ(planes->time(), frame.time()) << name;
                    sums.push_back(md5(planar(*planes)));
                }
            };
            for (const auto& packet : packets) {
                const auto frames = decoder->decode(packet);
                ASSERT_TRUE(frames) << name << " at " << packet.time << ": " << frames.error();
                take(*frames);
            }
            const auto rest = decoder->flush();
            ASSERT_TRUE(rest) << name << ": " << rest.error();
            take(*rest);

            const auto expected = expected_checksums(name);
            ASSERT_FALSE(expected.empty()) << name;
            EXPECT_EQ(sums, expected) << name;

            auto shown = packets | std::views::transform([](const media::packet& packet) -> auto {
                             return std::pair{packet.time, packet.duration};
                         }) |
                         std::ranges::to<std::vector>();
            std::ranges::sort(shown);
            EXPECT_EQ(times, shown) << name << ": a frame carries the time and duration of its packet";
            decoded++;

            const auto trace = take_trace();
            EXPECT_FALSE(std::ranges::any_of(
                trace, [](std::string_view line) -> bool { return line.starts_with("hand over"); }))
                << name << ": a picture goes between the queues without a hidden submit";
            if (has_sessions(stream.codec)) {
                EXPECT_TRUE(std::ranges::any_of(trace, [](std::string_view line) -> bool {
                    return line.starts_with("submit decode") && line.contains("claims") &&
                           line.contains("releases");
                })) << name;
            }
        }
        if (decoded == 0) {
            GTEST_SKIP() << "the device decodes none of the fixtures' codecs";
        }
    }

    TEST_F(media_video, a_texture_of_every_fixture_frame_is_what_convert_gives_within_one_code_value) {
        for (const std::string_view name : fixtures) {
            if (!decodes(name)) {
                continue;
            }

            const auto [stream, packets] = read_clip(std::string{name} + ".mp4");
            auto decoder = media::vk::video_decoder::make(device(), stream);
            ASSERT_TRUE(decoder) << name << ": " << decoder.error();

            auto furthest = 0;
            auto count = 0uz;
            for (const auto& packet : packets) {
                const auto frames = decoder->decode(packet);
                ASSERT_TRUE(frames) << name << ": " << frames.error();
                for (const auto& frame : *frames) {
                    const auto texture = media::vk::texture(device(), frame, {.orient = false});
                    ASSERT_TRUE(texture) << name << ": " << texture.error();
                    const auto wide = frame.info().format != media::frame_format::nv12;
                    EXPECT_EQ(texture->format(),
                              wide ? gpu::vk::format::r16g16b16a16_unorm : gpu::vk::format::r8g8b8a8_srgb);

                    const auto shown = media::vk::read(device(), *texture);
                    ASSERT_TRUE(shown) << name << ": " << shown.error();
                    const auto planes = media::vk::read(device(), frame);
                    ASSERT_TRUE(planes) << name << ": " << planes.error();
                    const auto converted = planes->to_image(shown->info().format);
                    ASSERT_TRUE(converted) << name << ": " << converted.error();

                    furthest = std::max(furthest, deviation(shown->bytes(), converted->bytes(), wide));
                    count++;
                }
            }

            RecordProperty(std::string{name}, furthest);
            EXPECT_GT(count, 0uz) << name;
            EXPECT_LE(furthest, 1) << name;

            const auto trace = take_trace();
            EXPECT_FALSE(std::ranges::any_of(trace, [](std::string_view line) -> bool {
                return line.starts_with("hand over");
            })) << name;
        }
    }

    TEST_F(media_video,
           a_frame_converts_with_its_chroma_where_its_stream_says_it_sits_on_the_gpu_and_the_cpu) {
        const auto cases = std::to_array<
            std::tuple<std::string_view, std::optional<media::chroma_siting>, media::chroma_siting>>({
            {"h264_tools", std::nullopt, media::chroma_siting::left},
            {"h264_tools", media::chroma_siting::center, media::chroma_siting::center},
            {"h264_tools", media::chroma_siting::top_left, media::chroma_siting::top_left},
            {"h264_tools", media::chroma_siting::top, media::chroma_siting::top},
            {"h264_tools", media::chroma_siting::bottom_left, media::chroma_siting::bottom_left},
            {"h264_tools", media::chroma_siting::bottom, media::chroma_siting::bottom},
            {"av1_8bit", std::nullopt, media::chroma_siting::unspecified},
            {"h265_10bit", std::nullopt, media::chroma_siting::left},
            {"h265_10bit", media::chroma_siting::top_left, media::chroma_siting::top_left},
            {"h265_10bit", media::chroma_siting::bottom, media::chroma_siting::bottom},
        });
        for (const auto& [name, stated, siting] : cases) {
            SCOPED_TRACE(std::format("{}, chroma sited {}", name, std::to_underlying(siting)));
            if (!decodes(name)) {
                continue;
            }

            auto [stream, packets] = read_clip(std::string{name} + ".mp4");
            if (stated) {
                stream.frames.siting = *stated;
            }
            auto decoder = media::vk::video_decoder::make(device(), stream);
            ASSERT_TRUE(decoder) << decoder.error();
            auto frames = std::vector<media::vk::frame>{};
            for (const auto& packet : packets) {
                auto decoded = decoder->decode(packet);
                ASSERT_TRUE(decoded) << decoded.error();
                frames.append_range(*std::move(decoded));
            }
            ASSERT_FALSE(frames.empty());

            auto from_centred = std::int32_t{};
            for (const auto& frame : frames) {
                EXPECT_EQ(frame.info().siting, siting);
                const auto planes = media::vk::read(device(), frame);
                ASSERT_TRUE(planes) << planes.error();
                const auto texture = media::vk::texture(device(), frame, {.orient = false});
                ASSERT_TRUE(texture) << texture.error();
                const auto shown = media::vk::read(device(), *texture);
                ASSERT_TRUE(shown) << shown.error();
                const auto converted = planes->to_image(shown->info().format);
                ASSERT_TRUE(converted) << converted.error();

                const auto wide = planes->info().format != media::frame_format::nv12;
                const auto expected = sited_rgba(*planes, siting);
                EXPECT_LE(deviation(shown->bytes(), expected, wide), 1)
                    << "the texture, frame " << frame.time();
                EXPECT_LE(deviation(converted->bytes(), expected, wide), 1)
                    << "the cpu, frame " << frame.time();
                from_centred = std::max(
                    from_centred,
                    deviation(converted->bytes(), sited_rgba(*planes, media::chroma_siting::center), wide));
            }
            if (siting != media::chroma_siting::center) {
                EXPECT_GT(from_centred, 1) << "the picture tells this siting from centred";
            }
        }
    }

    TEST_F(media_video, a_texture_takes_the_asked_format_usage_and_the_stream_s_orientation) {
        if (!decodes("av1")) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        for (const auto& turn : turns) {
            auto stored = std::vector<std::uint8_t>{};
            for (auto down = 0U; down < turn.values.size() / turn.width; down++) {
                for (auto across = 0U; across < turn.width; across++) {
                    const auto [column, row] = stored_pixel(turn.orientation, across, down, 3, 2);
                    stored.push_back(static_cast<std::uint8_t>((row * 3) + column + 1));
                }
            }
            ASSERT_EQ(stored, turn.values) << "the test's own turn " << std::to_underlying(turn.orientation);
        }

        auto [stream, packets] = read_clip("av1_odd.mp4");
        for (const auto& turn : turns) {
            stream.orientation = turn.orientation;
            auto decoder = media::vk::video_decoder::make(device(), stream);
            ASSERT_TRUE(decoder) << decoder.error();
            const auto frames = decoder->decode(packets[0]);
            ASSERT_TRUE(frames) << frames.error();
            ASSERT_EQ(frames->size(), 1U);
            const auto& frame = frames->front();
            EXPECT_EQ(frame.orientation(), turn.orientation);

            const auto planes = media::vk::read(device(), frame);
            ASSERT_TRUE(planes) << planes.error();
            EXPECT_EQ(planes->orientation(), turn.orientation) << "read hands the frame's orientation on";
            const auto upright = planes->to_image(media::pixel_format::rgba8);
            ASSERT_TRUE(upright) << upright.error();
            const auto width = frame.info().width;
            const auto height = frame.info().height;

            const auto turned =
                media::vk::texture(device(), frame, {.format = gpu::vk::format::r8g8b8a8_unorm});
            ASSERT_TRUE(turned) << turned.error();
            const auto shown = media::vk::read(device(), *turned);
            ASSERT_TRUE(shown) << shown.error();
            const auto sideways = turn.width == 2;
            ASSERT_EQ(shown->info().width, sideways ? height : width);
            ASSERT_EQ(shown->info().height, sideways ? width : height);

            auto furthest = 0;
            for (auto down = 0U; down < shown->info().height; down++) {
                for (auto across = 0U; across < shown->info().width; across++) {
                    const auto [column, row] = stored_pixel(turn.orientation, across, down, width, height);
                    const auto into = ((std::size_t{down} * shown->info().width) + across) * 4;
                    const auto from = ((std::size_t{row} * width) + column) * 4;
                    furthest = std::max(furthest, deviation(shown->bytes().subspan(into, 4),
                                                            upright->bytes().subspan(from, 4), false));
                }
            }
            EXPECT_LE(furthest, 1) << "orientation " << std::to_underlying(turn.orientation);

            const auto kept = media::vk::texture(device(), frame, {.orient = false});
            ASSERT_TRUE(kept) << kept.error();
            EXPECT_EQ(kept->extent().width, width);
            EXPECT_EQ(kept->extent().height, height);
        }

        stream.orientation = media::orientation::upright;
        auto decoder = media::vk::video_decoder::make(device(), stream);
        ASSERT_TRUE(decoder) << decoder.error();
        const auto frames = decoder->decode(packets[0]);
        ASSERT_TRUE(frames) << frames.error();
        ASSERT_EQ(frames->size(), 1U);
        const auto& frame = frames->front();
        const auto planes = media::vk::read(device(), frame);
        ASSERT_TRUE(planes) << planes.error();

        for (const auto format : {gpu::vk::format::r8g8b8a8_unorm, gpu::vk::format::b8g8r8a8_srgb,
                                  gpu::vk::format::r16g16b16a16_unorm, gpu::vk::format::r8_unorm,
                                  gpu::vk::format::r8g8_unorm, gpu::vk::format::r16_unorm}) {
            const auto texture = media::vk::texture(device(), frame, {.format = format, .name = "asked"});
            ASSERT_TRUE(texture) << texture.error();
            EXPECT_EQ(texture->format(), format);
            EXPECT_EQ(texture->home(), gpu::vk::access::shader_read);

            const auto shown = media::vk::read(device(), *texture);
            ASSERT_TRUE(shown) << shown.error();
            const auto converted = planes->to_image(shown->info().format);
            ASSERT_TRUE(converted) << converted.error();
            const auto wide = media::detail::layout_of(shown->info().format).sample_bytes == 2;
            EXPECT_LE(deviation(shown->bytes(), converted->bytes(), wide), 1) << std::to_underlying(format);
        }

        const auto stored = media::vk::texture(
            device(), frame,
            {.format = gpu::vk::format::r8g8b8a8_unorm, .usage = gpu::vk::image_usage::storage});
        ASSERT_TRUE(stored) << stored.error();
        EXPECT_EQ(stored->home(), gpu::vk::access::shader_write);
        EXPECT_TRUE(media::vk::read(device(), *stored));

        EXPECT_TRUE(
            has_error(media::vk::texture(device(), frame, {.format = gpu::vk::format::r32g32b32a32_sfloat}),
                      media::error_code::invalid_argument,
                      "a texture's format is one of r8_unorm, r8g8_unorm, r8g8b8a8_unorm"));
        const auto other = gpu::vk::device::make(instance(), {.name = "other"});
        ASSERT_TRUE(other) << other.error();
        EXPECT_TRUE(has_error(media::vk::texture(*other, frame), media::error_code::invalid_argument,
                              "the frame was decoded on another device"));
    }

    TEST_F(media_video,
           a_texture_comes_out_whole_when_its_frame_is_dropped_at_once_and_the_picture_decoded_again) {
        if (!decodes("av1")) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto [stream, packets] = read_clip("av1_8bit.mp4");
        auto expected = std::vector<media::image>{};
        {
            auto decoder = media::vk::video_decoder::make(device(), stream);
            ASSERT_TRUE(decoder) << decoder.error();
            for (const auto& packet : packets) {
                const auto frames = decoder->decode(packet);
                ASSERT_TRUE(frames) << frames.error();
                for (const auto& frame : *frames) {
                    const auto planes = media::vk::read(device(), frame);
                    ASSERT_TRUE(planes) << planes.error();
                    auto converted = planes->to_image(media::pixel_format::rgba8);
                    ASSERT_TRUE(converted) << converted.error();
                    expected.push_back(*std::move(converted));
                }
            }
        }
        std::ignore = take_trace();

        auto textures = std::vector<gpu::vk::image>{};
        auto pictures = std::vector<VkImage>{};
        {
            auto held = gpu::tests::gate{device(), device().queue()};
            auto opener = std::thread{[&] -> void {
                std::this_thread::sleep_for(std::chrono::milliseconds{300});
                held.open();
            }};

            [&] -> void {
                auto decoder = media::vk::video_decoder::make(device(), stream);
                ASSERT_TRUE(decoder) << decoder.error();
                for (const auto& packet : packets) {
                    auto frames = decoder->decode(packet);
                    ASSERT_TRUE(frames) << frames.error();
                    for (const auto& frame : *frames) {
                        auto texture = media::vk::texture(device(), frame);
                        ASSERT_TRUE(texture) << texture.error();
                        textures.push_back(*std::move(texture));
                        pictures.push_back(frame.image().handle());
                    }
                    frames->clear();
                }
            }();

            opener.join();
            ASSERT_TRUE(device().wait_idle());
        }

        ASSERT_EQ(textures.size(), expected.size());
        auto reused = pictures;
        std::ranges::sort(reused);
        EXPECT_NE(std::ranges::adjacent_find(reused), reused.end()) << "no picture was decoded into twice";

        for (auto i = 0uz; i < textures.size(); i++) {
            const auto shown = media::vk::read(device(), textures[i]);
            ASSERT_TRUE(shown) << shown.error();
            EXPECT_LE(deviation(shown->bytes(), expected[i].bytes(), false), 1) << "frame " << i;
        }

        const auto trace = take_trace();
        EXPECT_FALSE(std::ranges::any_of(
            trace, [](std::string_view line) -> bool { return line.starts_with("hand over"); }));
        if (has_sessions("av1")) {
            EXPECT_TRUE(std::ranges::any_of(trace, [](std::string_view line) -> bool {
                return line.starts_with("submit decode") && line.contains("claims");
            }));
        }
    }

    TEST_F(media_video, a_video_walks_every_fixture_to_its_checksums_and_seeks_to_the_frame_on_screen) {
        static_assert(media::vk::frame_decoder<media::vk::video_decoder>);

        for (const std::string_view name : {
                 "av1_8bit",
                 "av1_10bit",
                 "av1_odd",
                 "av1_tools",
                 "h264_bframes",
                 "h264_tools",
                 "h264_open",
                 "h265_10bit",
                 "h265_tools",
             }) {
            if (!decodes(name)) {
                continue;
            }

            walk_and_seek(device(), std::string{name} + ".mp4", expected_checksums(name));

            auto opened = media::vk::video::open(device(), fixture(std::string{name} + ".mp4"));
            ASSERT_TRUE(opened) << name << ": " << opened.error();
            auto clip = std::optional{*std::move(opened)};
            ASSERT_TRUE(clip->seek(std::chrono::nanoseconds{}));
            auto first = clip->next();
            ASSERT_TRUE(first && *first) << name;
            const auto planes = media::vk::read(device(), **first);
            ASSERT_TRUE(planes) << planes.error();
            const auto converted = planes->to_image(planes->info().format == media::frame_format::nv12
                                                        ? media::pixel_format::rgba8
                                                        : media::pixel_format::rgba16);
            ASSERT_TRUE(converted) << converted.error();

            auto texture = std::optional<gpu::vk::image>{};
            {
                auto gated = gpu::tests::gate{device(), device().queue()};
                auto made = media::vk::texture(device(), **first, {.orient = false});
                ASSERT_TRUE(made) << made.error();
                texture = *std::move(made);
                first->reset();
                clip.reset();
                gated.open();
                ASSERT_TRUE(device().wait_idle());
            }

            const auto shown = media::vk::read(device(), *texture);
            ASSERT_TRUE(shown) << shown.error();
            EXPECT_LE(deviation(shown->bytes(), converted->bytes(),
                                converted->info().format == media::pixel_format::rgba16),
                      1)
                << name << ": a texture outlives its frame and its video";
        }
    }

    TEST_F(media_video,
           a_matroska_clip_walks_to_its_mp4_twins_checksums_and_seeks_with_or_without_durations) {
        for (const auto& [file, twin] : std::to_array<std::pair<std::string_view, std::string_view>>({
                 {"av1_cues_last.mkv", "av1_8bit"},
                 {"av1_cues_first.webm", "av1_10bit"},
                 {"av1_live.webm", "av1_odd"},
                 {"av1_groups.mkv", "av1_tools"},
                 {"h264_interleaved.mkv", "h264_bframes"},
                 {"h265_pq.mkv", "h265_10bit"},
             })) {
            if (!decodes(twin)) {
                continue;
            }

            walk_and_seek(device(), file, expected_checksums(twin));
        }
    }

    TEST_F(media_video, an_h264_idr_picture_with_new_parameter_sets_first_shows_the_pictures_still_waiting) {
        if (!decodes("h264")) {
            GTEST_SKIP() << "the device has no video decode queue for H.264";
        }

        const auto first = read_clip("h264_bframes.mp4");
        const auto second = read_clip("h264_tools.mp4");
        auto decoder = media::vk::video_decoder::make(device(), first.video);
        ASSERT_TRUE(decoder) << decoder.error();

        auto sums = std::vector<std::string>{};
        auto sizes = std::vector<std::pair<std::uint32_t, std::uint32_t>>{};
        const auto take =
            [&](const std::expected<std::vector<media::vk::frame>, rei::error>& frames) -> void {
            ASSERT_TRUE(frames) << frames.error();
            for (const auto& frame : *frames) {
                const auto planes = media::vk::read(device(), frame);
                ASSERT_TRUE(planes) << planes.error();
                sums.push_back(md5(planar(*planes)));
                sizes.emplace_back(frame.info().width, frame.info().height);
            }
        };

        for (const auto& packet : first.packets) {
            take(decoder->decode(packet));
        }
        const auto waiting = sums.size();
        take(decoder->decode(joined({avc_sets(second.video.config), second.packets.front().data})));
        for (const auto& packet : std::span{second.packets}.subspan(1)) {
            take(decoder->decode(packet));
        }
        take(decoder->flush());

        auto expected = expected_checksums("h264_bframes");
        EXPECT_LT(waiting, expected.size()) << "the first clip leaves pictures waiting for output";
        expected.append_range(expected_checksums("h264_tools"));
        EXPECT_EQ(sums, expected);
        ASSERT_EQ(sizes.size(), expected.size());
        EXPECT_EQ(sizes[first.packets.size() - 1], std::pair(192U, 128U));
        EXPECT_EQ(sizes[first.packets.size()], std::pair(176U, 112U));
    }

    TEST_F(media_video, frames_held_unread_keep_their_pictures_and_a_frame_shown_again_is_a_second_handle) {
        if (!decodes("av1")) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto [stream, packets] = read_clip("av1_8bit.mp4");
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
        if (!decodes("av1")) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto [stream, packets] = read_clip("av1_8bit.mp4");
        const auto deeper = read_clip("av1_10bit.mp4");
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
                keep(deeper.packets[i], deeper_expected[i]);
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
        if (!decodes("av1")) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto [stream, packets] = read_clip("av1_8bit.mp4");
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
        if (!decodes("av1") || !has_sessions("av1")) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        const auto [stream, packets] = read_clip("av1_8bit.mp4");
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
        const auto [stream, packets] = read_clip("av1_8bit.mp4");
        const auto plain = gpu::vk::device::make(instance(), {.name = "plain"});
        ASSERT_TRUE(plain) << plain.error();
#if defined(__APPLE__)
        EXPECT_EQ(media::vk::video_decoder::supports(*plain, stream).has_value(), decodes("av1"))
            << "VideoToolbox needs no video decode queue";
        EXPECT_EQ(media::vk::video_decoder::make(*plain, stream).has_value(), decodes("av1"));
#else
        EXPECT_TRUE(has_error(media::vk::video_decoder::supports(*plain, stream),
                              media::error_code::not_supported, "was made without a video decode queue"));
        EXPECT_TRUE(has_error(media::vk::video_decoder::make(*plain, stream),
                              media::error_code::not_supported, "was made without a video decode queue"));
#endif

        auto foreign = stream;
        foreign.codec = "vp9";
        EXPECT_TRUE(has_error(media::vk::video_decoder::make(device(), foreign),
                              media::error_code::unknown_format, "av1, h264"));

        if (!decodes("av1")) {
            GTEST_SKIP() << "the device has no video decode queue for AV1";
        }

        EXPECT_TRUE(media::vk::video_decoder::supports(device(), stream));

        const auto wide = media::video_stream{
            .codec = "h264",
            .config = bytes_from({1, 100, 0, 30, 0xff, 0xe0, 0}),
            .frames = {.width = 8192, .height = 4352},
        };
        if (decodes("h264") && has_sessions("h264")) {
            EXPECT_TRUE(has_error(media::vk::video_decoder::supports(device(), wide),
                                  media::error_code::not_supported,
                                  "decodes h264 from 64x64 up to 4096x4096"));
        }

        const auto deep = media::video_stream{
            .codec = "av1",
            .frames = {.width = 176, .height = 144, .format = media::frame_format::p012},
        };
        const auto huge = media::video_stream{.codec = "av1", .frames = {.width = 16384, .height = 8704}};
        if (has_sessions("av1")) {
            EXPECT_TRUE(has_error(media::vk::video_decoder::supports(device(), deep),
                                  media::error_code::not_supported, "has no decoder for av1 at 12 bits"));
            EXPECT_TRUE(has_error(media::vk::video_decoder::make(device(), huge),
                                  media::error_code::not_supported,
                                  "and the stream's frames are up to 16384x8704"));
        } else {
            EXPECT_TRUE(has_error(media::vk::video_decoder::supports(device(), deep),
                                  media::error_code::not_supported, "have 12 bits a sample"));
            EXPECT_TRUE(has_error(media::vk::video_decoder::make(device(), deep),
                                  media::error_code::not_supported, "have 12 bits a sample"));
        }
    }

    TEST_F(media_video, a_file_gives_its_pictures_and_sound_in_the_order_they_are_presented) {
        const auto info = media::sound_info{.rate = 48'000, .channels = media::mono};
        const auto tone = std::vector<float>(48'000, 0.25f);
        const auto sound = media::sound::make(info, tone);
        ASSERT_TRUE(sound) << sound.error();
        const auto alone = scratch() / "file_alone.wav";
        ASSERT_TRUE(sound->save(alone));

        const auto heard = [](media::vk::file& file) -> std::size_t {
            auto samples = 0uz;
            for (auto next = file.next(); next && *next; next = file.next()) {
                const auto* const piece = std::get_if<media::sound>(&**next);
                EXPECT_NE(piece, nullptr);
                samples += piece != nullptr ? piece->samples().data.size() : 0;
            }

            return samples;
        };
        auto only = media::vk::file::open(device(), alone);
        ASSERT_TRUE(only) << only.error();
        EXPECT_FALSE(only->video());
        EXPECT_TRUE(only->audio());
        EXPECT_EQ(heard(*only), 48'000uz);
        ASSERT_TRUE(only->seek(std::chrono::milliseconds{750}));
        EXPECT_EQ(heard(*only), 12'000uz);

        const auto clip = read_clip("av1_8bit.mp4");
        const auto pcm = media::audio_stream{
            .codec = "pcm_s16le",
            .sound = info,
            .time_base = {.numerator = 1, .denominator = info.rate},
        };
        const auto both = scratch() / "file_both.mkv";
        auto muxer = media::basic_muxer<media::matroska>::create(
            both, std::array{media::track_info{.stream = clip.video}, media::track_info{.stream = pcm}});
        ASSERT_TRUE(muxer) << muxer.error();
        for (const auto& packet : clip.packets) {
            ASSERT_TRUE(muxer->write(packet, 0));
        }
        for (auto i = 0; i < 25; i++) {
            ASSERT_TRUE(muxer->write(
                {.data = std::vector<std::byte>(1'920), .time = i * 960, .duration = 960, .key = true}, 1));
        }
        ASSERT_TRUE(muxer->close());

        auto file = media::vk::file::open(device(), both);
        if (!decodes("av1")) {
            EXPECT_TRUE(has_error(file, media::error_code::not_supported, "file_both.mkv"));
            return;
        }
        ASSERT_TRUE(file) << file.error();

        const auto base = file->video()->stream().time_base;
        auto pictures = 0uz;
        auto shown = std::chrono::nanoseconds{};
        auto played = std::chrono::nanoseconds{};
        while (true) {
            const auto before = file->audio()->position();
            auto next = file->next();
            ASSERT_TRUE(next) << next.error();
            if (!*next) {
                break;
            }
            if (const auto* const picture = std::get_if<media::vk::frame>(&**next)) {
                shown = base.to_duration(picture->time());
                EXPECT_TRUE(shown < before || before >= std::chrono::milliseconds{500}) << pictures;
                pictures++;
            } else {
                EXPECT_GE(before, played);
                EXPECT_TRUE(pictures == 0 || pictures == clip.packets.size() || before >= shown);
                played = before;
            }
        }

        EXPECT_EQ(pictures, clip.packets.size());
        EXPECT_EQ(file->audio()->position(), std::chrono::milliseconds{500});
    }

    static_assert(
        media::vk::detail::vulkan_codec<media::h265>::every_slot &&
            !media::vk::detail::vulkan_codec<media::h264>::every_slot &&
            !media::vk::detail::vulkan_codec<media::av1>::every_slot,
        "H.265 sessions declare the device's DPB slots: RADV sizes the HEVC context from maxDpbSlots, and a "
        "tall tiled stream overran it with fewer than 17");

    TEST(media_vk_session,
         a_slot_holds_a_reference_only_after_reference_setup_and_other_references_are_refused) {
        {
            SCOPED_TRACE("av1");
            const auto refreshing = StdVideoDecodeAV1PictureInfo{.refresh_frame_flags = 1};
            const auto showing = StdVideoDecodeAV1PictureInfo{.refresh_frame_flags = 0};
            const auto kept = VkVideoDecodeAV1PictureInfoKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR,
                .pStdPictureInfo = &refreshing,
            };
            const auto dropped = VkVideoDecodeAV1PictureInfoKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_AV1_PICTURE_INFO_KHR,
                .pStdPictureInfo = &showing,
            };
            check_slots<media::av1>(kept, dropped);
        }
        {
            SCOPED_TRACE("h264");
            const auto reference = StdVideoDecodeH264PictureInfo{.flags = {.is_reference = 1}};
            const auto other = StdVideoDecodeH264PictureInfo{.flags = {.is_reference = 0}};
            const auto kept = VkVideoDecodeH264PictureInfoKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR,
                .pStdPictureInfo = &reference,
            };
            const auto dropped = VkVideoDecodeH264PictureInfoKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR,
                .pStdPictureInfo = &other,
            };
            check_slots<media::h264>(kept, dropped);
        }
        {
            SCOPED_TRACE("h265");
            const auto reference = StdVideoDecodeH265PictureInfo{.flags = {.IsReference = 1}};
            const auto other = StdVideoDecodeH265PictureInfo{.flags = {.IsReference = 0}};
            const auto kept = VkVideoDecodeH265PictureInfoKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_PICTURE_INFO_KHR,
                .pStdPictureInfo = &reference,
            };
            const auto dropped = VkVideoDecodeH265PictureInfoKHR{
                .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H265_PICTURE_INFO_KHR,
                .pStdPictureInfo = &other,
            };
            check_slots<media::h265>(kept, dropped);
        }
    }
} // namespace rei::media::tests
