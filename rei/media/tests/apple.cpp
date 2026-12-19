#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/media/backend/apple/picture.hpp"
#include "rei/media/backend/apple/pixel_buffer.hpp"
#include "rei/media/backend/picture.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace rei {
    namespace {
        using media::tests::has_error;

        class apple_video : public testing::Test {
          private:
            struct log {
                std::mutex mutex;
                std::vector<std::string> messages;
            };

            std::shared_ptr<apple_video::log> m_log{std::make_shared<apple_video::log>()};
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
                        const auto lock = std::scoped_lock{log->mutex};
                        if (message.severity >= gpu::vk::severity::warning) {
                            log->messages.push_back(std::format("{}: {}", message.id, message.text));
                        }
                    },
                });
                if (!instance && unavailable(instance.error())) {
                    GTEST_SKIP() << instance.error();
                }
                ASSERT_TRUE(instance) << instance.error();

                auto device = gpu::vk::device::make(*instance, {.name = "apple video"});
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

            [[nodiscard]] auto device() const -> const gpu::vk::device& { return *m_device; }
        };

        struct planes {
            std::vector<std::byte> luma;
            std::vector<std::byte> chroma;

            auto operator==(const planes& other) const -> bool = default;
        };

        auto patterned(media::frame_format format, std::uint32_t width, std::uint32_t height) -> planes {
            const auto sample = format == media::frame_format::nv12 ? 1uz : 2uz;
            const auto fill = [&](std::size_t count, std::uint32_t seed) -> std::vector<std::byte> {
                auto bytes = std::vector<std::byte>(count);
                for (auto i = 0uz; i < count; i++) {
                    bytes[i] = static_cast<std::byte>(((i * 31) + (i / 7) + seed) & 0xffU);
                }

                return bytes;
            };

            return {
                .luma = fill(std::size_t{width} * height * sample, 3),
                .chroma = fill(std::size_t{(width + 1) / 2} * ((height + 1) / 2) * 2 * sample, 101),
            };
        }

        auto planes_of(const media::apple::pixel_buffer& buffer) -> planes {
            auto read = planes{};
            const auto done =
                buffer.read([&](std::span<const std::byte> luma, std::span<const std::byte> chroma) -> void {
                    read.luma.assign_range(luma);
                    read.chroma.assign_range(chroma);
                });
            EXPECT_TRUE(done) << done.error();
            return read;
        }
    } // namespace

    TEST(apple_pixel_buffer, planes_are_written_and_read_packed_whatever_the_rows_stride) {
        for (const auto format : {media::frame_format::nv12, media::frame_format::p010}) {
            for (const auto [width, height] :
                 {std::pair{640U, 360U}, std::pair{854U, 480U}, std::pair{321U, 179U}}) {
                SCOPED_TRACE(std::format("format {}, {}x{}", std::to_underlying(format), width, height));
                auto buffer = media::apple::pixel_buffer::make(format, media::range::limited, width, height);
                ASSERT_TRUE(buffer) << buffer.error();
                EXPECT_EQ(buffer->width(), width);
                EXPECT_EQ(buffer->height(), height);
                EXPECT_EQ(buffer->format(), format);

                const auto pattern = patterned(format, width, height);
                ASSERT_TRUE(buffer->write(pattern.luma, pattern.chroma));
                EXPECT_EQ(planes_of(*buffer), pattern);
                EXPECT_TRUE(has_error(buffer->write(std::span{pattern.luma}.first(width), pattern.chroma),
                                      media::error_code::invalid_argument, "plane 0"));
            }
        }

        EXPECT_TRUE(has_error(
            media::apple::pixel_buffer::make(media::frame_format::p012, media::range::limited, 64, 64),
            media::error_code::not_supported, "none of 12 bits"));
    }

    TEST_F(apple_video, a_pixel_buffer_goes_into_a_two_plane_image_and_comes_back_out) {
        namespace detail = media::vk::detail;

        for (const auto format : {media::frame_format::nv12, media::frame_format::p010}) {
            SCOPED_TRACE(std::format("format {}", std::to_underlying(format)));
            const auto usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst |
                               gpu::vk::image_usage::transfer_src;

            auto source = media::apple::pixel_buffer::make(format, media::range::limited, 854, 480);
            ASSERT_TRUE(source) << source.error();
            const auto pattern = patterned(format, 854, 480);
            ASSERT_TRUE(source->write(pattern.luma, pattern.chroma));

            const auto image = detail::planes_image(device(), format, 854, 480, usage, "planes");
            ASSERT_TRUE(image) << image.error();
            const auto queue = device().queue();
            auto commands = queue.record("upload");
            ASSERT_TRUE(detail::upload(commands, *source, *image));
            const auto uploaded = queue.submit(std::move(commands));
            ASSERT_TRUE(uploaded) << uploaded.error();

            auto back = media::apple::pixel_buffer::make(format, media::range::limited, 854, 480);
            ASSERT_TRUE(back) << back.error();
            ASSERT_TRUE(detail::download(device(), *image, *uploaded, *back));
            EXPECT_EQ(planes_of(*back), pattern);

            auto odd = media::apple::pixel_buffer::make(format, media::range::limited, 321, 179);
            ASSERT_TRUE(odd) << odd.error();
            const auto uneven = patterned(format, 321, 179);
            ASSERT_TRUE(odd->write(uneven.luma, uneven.chroma));
            const auto grown = detail::planes_image(device(), format, 321, 179, usage, "grown");
            ASSERT_TRUE(grown) << grown.error();
            EXPECT_EQ(grown->extent().width, 322U);
            EXPECT_EQ(grown->extent().height, 180U);
            commands = queue.record("upload odd");
            ASSERT_TRUE(detail::upload(commands, *odd, *grown));
            const auto padded = queue.submit(std::move(commands));
            ASSERT_TRUE(padded) << padded.error();

            auto even = media::apple::pixel_buffer::make(format, media::range::limited, 322, 180);
            ASSERT_TRUE(even) << even.error();
            ASSERT_TRUE(detail::download(device(), *grown, *padded, *even));
            const auto sample = format == media::frame_format::nv12 ? 1uz : 2uz;
            const auto read = planes_of(*even);
            const auto row = 322 * sample;
            const auto last = std::span{read.luma}.subspan(178 * row, row);
            EXPECT_TRUE(std::ranges::equal(last.first(321 * sample),
                                           std::span{uneven.luma}.subspan(178 * 321 * sample, 321 * sample)));
            EXPECT_TRUE(
                std::ranges::equal(last.subspan(321 * sample, sample), last.subspan(320 * sample, sample)))
                << "the column past an odd width repeats the last one";
            EXPECT_TRUE(std::ranges::equal(std::span{read.luma}.subspan(179 * row, row), last))
                << "the row past an odd height repeats the last one";
            EXPECT_EQ(read.chroma, uneven.chroma);

            EXPECT_TRUE(has_error(detail::download(device(), *grown, *padded, *back),
                                  media::error_code::invalid_argument, "doesn't go into"));
        }
    }

    TEST_F(apple_video, the_rgb_pass_fills_a_two_plane_image_made_without_video_profiles) {
        namespace detail = media::vk::detail;

        struct wanted {
            media::frame_format format;
            gpu::vk::format pixels;
            std::array<std::uint32_t, 3> yuv;
        };

        for (const auto& [format, pixels, yuv] : {
                 wanted{media::frame_format::nv12, gpu::vk::format::r8g8b8a8_unorm, {63, 102, 240}},
                 wanted{media::frame_format::p010, gpu::vk::format::r16g16b16a16_unorm, {250, 409, 960}},
             }) {
            SCOPED_TRACE(std::format("format {}", std::to_underlying(format)));
            const auto wide = format != media::frame_format::nv12;
            auto red = std::vector<std::byte>{};
            for (auto i = 0U; i < 64U * 32U; i++) {
                if (wide) {
                    red.append_range(std::array{std::byte{0xff}, std::byte{0xff}, std::byte{0}, std::byte{0},
                                                std::byte{0}, std::byte{0}, std::byte{0xff},
                                                std::byte{0xff}});
                } else {
                    red.append_range(
                        std::array{std::byte{0xff}, std::byte{0}, std::byte{0}, std::byte{0xff}});
                }
            }

            const auto source = gpu::vk::image::make(
                device(), {
                              .format = pixels,
                              .extent = {.width = 64, .height = 32},
                              .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_dst,
                              .name = "rendered",
                          });
            ASSERT_TRUE(source) << source.error();
            auto image = detail::planes_image(
                device(), format, 64, 32, gpu::vk::image_usage::storage | gpu::vk::image_usage::transfer_src,
                "input");
            if (has_error(image, gpu::vk::error_code::invalid_argument, "images with this usage")) {
                GTEST_SKIP() << "the device has no two-plane images that a pass writes";
            }

            ASSERT_TRUE(image) << image.error();
            const auto input = detail::input_picture::make(*std::move(image), "input");
            ASSERT_TRUE(input) << input.error();
            const auto pass = detail::picture_pass::make(device(), format, media::matrix::bt709,
                                                         media::chroma_siting::left);
            ASSERT_TRUE(pass) << pass.error();

            const auto queue = device().queue();
            auto commands = queue.record("convert");
            commands.upload(*source, red);
            ASSERT_TRUE(pass->record(commands, *source, *input));
            const auto converted = queue.submit(std::move(commands));
            ASSERT_TRUE(converted) << converted.error();

            auto buffer = media::apple::pixel_buffer::make(format, media::range::limited, 64, 32);
            ASSERT_TRUE(buffer) << buffer.error();
            ASSERT_TRUE(detail::download(device(), input->image, *converted, *buffer));

            const auto read = planes_of(*buffer);
            const auto value = [&](const std::vector<std::byte>& plane, std::size_t index) -> std::uint32_t {
                if (!wide) {
                    return std::to_integer<std::uint32_t>(plane[index]);
                }

                return (std::to_integer<std::uint32_t>(plane[index * 2]) |
                        (std::to_integer<std::uint32_t>(plane[(index * 2) + 1]) << 8U)) >>
                       6U;
            };
            EXPECT_NEAR(value(read.luma, 64 * 16 + 20), yuv[0], 1);
            EXPECT_NEAR(value(read.chroma, (32 * 8 + 10) * 2), yuv[1], 1);
            EXPECT_NEAR(value(read.chroma, ((32 * 8 + 10) * 2) + 1), yuv[2], 1);
        }
    }
} // namespace rei
