#include <algorithm>
#include <array>
#include <atomic>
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
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/gpu/vk.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/vk.hpp"

namespace rei::media::tests {
    namespace {
        using media::pixel_format;

        struct refusal {
            gpu::vk::image_options options;
            std::error_code code;
            std::string_view mentioned;
        };

        class media_vk : public testing::Test {
          private:
            struct log {
                std::mutex mutex;
                std::vector<std::string> messages;
                std::vector<std::string> trace;
            };

            std::shared_ptr<media_vk::log> m_log{std::make_shared<media_vk::log>()};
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

                auto device = gpu::vk::device::make(*instance);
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

            [[nodiscard]] auto take_trace() -> std::vector<std::string> {
                const auto lock = std::scoped_lock{m_log->mutex};
                return std::exchange(m_log->trace, {});
            }
        };

        auto frees_staging(const std::vector<std::string>& trace) -> bool {
            return std::ranges::any_of(trace, [](std::string_view line) -> bool {
                return line.starts_with("collect: freed") && line.contains("staging");
            });
        }
    } // namespace

    TEST_F(media_vk, uploads_into_every_format_and_reads_it_back) {
        const auto deep = gradient(pixel_format::rgb16);
        const auto row = deep.info().row_bytes();
        const auto stride = row + 6;
        auto padded = std::vector<std::byte>(stride * deep.height(), std::byte{0xab});
        for (auto y = std::uint32_t{}; y < deep.height(); y++) {
            std::ranges::copy(deep.bytes().subspan(y * row, row),
                              std::span{padded}.subspan(y * stride).begin());
        }

        const auto strided = media::const_pixels{.info = deep.info(), .data = padded, .stride = stride};
        const auto first = media::vk::upload(device(), strided);
        ASSERT_TRUE(first) << first.error();
        EXPECT_EQ(first->format(), gpu::vk::format::r16g16b16a16_unorm);
        EXPECT_FALSE(frees_staging(take_trace()));
        ASSERT_TRUE(device().wait_idle());
        EXPECT_TRUE(frees_staging(take_trace()));

        const auto every = std::to_array<std::pair<gpu::vk::format, pixel_format>>({
            {gpu::vk::format::r8_unorm, pixel_format::gray8},
            {gpu::vk::format::r8g8_unorm, pixel_format::gray_alpha8},
            {gpu::vk::format::r8g8b8a8_unorm, pixel_format::rgba8},
            {gpu::vk::format::r8g8b8a8_srgb, pixel_format::rgba8},
            {gpu::vk::format::b8g8r8a8_unorm, pixel_format::bgra8},
            {gpu::vk::format::b8g8r8a8_srgb, pixel_format::bgra8},
            {gpu::vk::format::r16_unorm, pixel_format::gray16},
            {gpu::vk::format::r16g16_unorm, pixel_format::gray_alpha16},
            {gpu::vk::format::r16g16b16a16_unorm, pixel_format::rgba16},
        });
        const auto packed = gradient(pixel_format::bgra8);

        for (const auto& [format, storage] : every) {
            for (const auto& source : {strided, packed.pixels()}) {
                const auto texture = media::vk::upload(device(), source, {.format = format});
                ASSERT_TRUE(texture) << texture.error();
                EXPECT_EQ(texture->format(), format);

                const auto read = media::vk::read(device(), *texture);
                ASSERT_TRUE(read) << read.error();
                EXPECT_EQ(read->format(), storage);
                EXPECT_EQ(read->color(), media::srgb);

                const auto expected = source.info.format == pixel_format::bgra8 ? packed.convert(storage)
                                                                                : deep.convert(storage);
                EXPECT_TRUE(std::ranges::equal(read->bytes(), expected.bytes()))
                    << std::to_underlying(format);
            }
        }

        const auto tagged = media::vk::read(device(), *first, {.color = media::linear_srgb});
        ASSERT_TRUE(tagged) << tagged.error();
        EXPECT_EQ(tagged->color(), media::linear_srgb);
        EXPECT_TRUE(std::ranges::equal(tagged->bytes(), deep.convert(pixel_format::rgba16).bytes()));
    }

    TEST_F(media_vk, chooses_four_channels_by_what_the_pixels_hold) {
        const auto untagged = media::color_space{
            .primaries = media::primaries::unspecified,
            .transfer = media::transfer::unspecified,
        };
        const auto chosen = std::to_array<std::tuple<pixel_format, media::color_space, gpu::vk::format>>({
            {pixel_format::rgb8, media::srgb, gpu::vk::format::r8g8b8a8_srgb},
            {pixel_format::gray8, untagged, gpu::vk::format::r8g8b8a8_srgb},
            {pixel_format::rgb8, {.transfer = media::transfer::bt709}, gpu::vk::format::r8g8b8a8_srgb},
            {pixel_format::bgra8, media::linear_srgb, gpu::vk::format::r8g8b8a8_unorm},
            {pixel_format::rgb8, {.transfer = media::transfer::gamma22}, gpu::vk::format::r8g8b8a8_unorm},
            {pixel_format::rgb8, media::rec2020_pq, gpu::vk::format::r8g8b8a8_unorm},
            {pixel_format::rgb8, {.transfer = media::transfer::hlg}, gpu::vk::format::r8g8b8a8_unorm},
            {pixel_format::gray_alpha16, media::linear_srgb, gpu::vk::format::r16g16b16a16_unorm},
        });
        for (const auto& [storage, color, format] : chosen) {
            const auto source =
                media::image::make({.width = 4, .height = 2, .format = storage, .color = color});
            ASSERT_TRUE(source) << source.error();

            const auto texture = media::vk::upload(device(), *source);
            ASSERT_TRUE(texture) << texture.error();
            EXPECT_EQ(texture->format(), format) << std::to_underlying(storage);
        }

        const auto loads = [&](const media::image& image, gpu::vk::format format,
                               pixel_format storage) -> void {
            const auto encoded = image.encode(media::png{});
            ASSERT_TRUE(encoded) << encoded.error();

            const auto texture = media::vk::decode<media::png>(device(), *encoded);
            ASSERT_TRUE(texture) << texture.error();
            EXPECT_EQ(texture->format(), format);

            const auto read = media::vk::read(device(), *texture);
            ASSERT_TRUE(read) << read.error();
            EXPECT_TRUE(std::ranges::equal(read->bytes(), image.convert(storage).bytes()));
        };
        loads(blocks(pixel_format::gray8), gpu::vk::format::r8g8b8a8_srgb, pixel_format::rgba8);
        loads(gradient(pixel_format::gray16), gpu::vk::format::r16g16b16a16_unorm, pixel_format::rgba16);

        const auto image = blocks(pixel_format::rgba8);
        for (const auto format : {gpu::vk::format::r8g8b8_unorm, gpu::vk::format::r32g32b32a32_sfloat}) {
            EXPECT_TRUE(has_error(media::vk::upload(device(), image, {.format = format}),
                                  media::error_code::invalid_argument,
                                  "a texture's format is one of r8_unorm, r8g8_unorm, r8g8b8a8_unorm"));
        }
        EXPECT_TRUE(has_error(media::vk::upload(device(), image, {.home = gpu::vk::access::manual}),
                              media::error_code::invalid_argument,
                              "a texture rei fills can't have the manual home"));
    }

    TEST_F(media_vk, loads_png_jpeg_and_avif_as_the_cpu_decodes_them) {
        const auto image = blocks(pixel_format::rgb8);
        const auto upright = image.encode(media::jpeg{.quality = 100});
        ASSERT_TRUE(upright) << upright.error();

        const auto turned = with_segment(*upright, 0xe1, exif(tiff(6, true)));
        const auto files = std::to_array<std::expected<std::vector<std::byte>, rei::error>>({
            image.encode(media::png{}),
            turned,
            image.encode(media::avif{.speed = 10}),
        });

        for (const auto& encoded : files) {
            ASSERT_TRUE(encoded) << encoded.error();

            const auto texture = media::vk::decode<media::png, media::jpeg, media::avif>(device(), *encoded);
            ASSERT_TRUE(texture) << texture.error();

            const auto read = media::vk::read(device(), *texture);
            const auto expected = media::image::decode<media::png, media::jpeg, media::avif>(
                *encoded, {.storage = pixel_format::rgba8});
            ASSERT_TRUE(read) << read.error();
            ASSERT_TRUE(expected) << expected.error();
            EXPECT_EQ(texture->extent().width, expected->width());
            EXPECT_TRUE(std::ranges::equal(read->bytes(), expected->bytes()));
        }

        const auto path = scratch() / "turned.jpg";
        ASSERT_TRUE(detail::write_file(path, turned));
        const auto loaded = media::vk::load<media::jpeg>(device(), path, {.name = "turned"});
        ASSERT_TRUE(loaded) << loaded.error();
        EXPECT_EQ(loaded->extent().width, 16U);
        EXPECT_EQ(loaded->extent().height, 24U);

        const auto upright_again = media::vk::read(device(), *loaded);
        ASSERT_TRUE(upright_again) << upright_again.error();
        EXPECT_EQ(block_values(*upright_again), turns[5].values);

        const auto translucent = gradient(pixel_format::rgba8).encode(media::png{});
        ASSERT_TRUE(translucent) << translucent.error();

        const auto premultiplied = media::vk::decode<media::png>(
            device(), *translucent, {.decode = {.alpha = media::alpha_mode::premultiplied}});
        const auto expected = media::image::decode<media::png>(
            *translucent, {.storage = pixel_format::rgba8, .alpha = media::alpha_mode::premultiplied});
        ASSERT_TRUE(premultiplied) << premultiplied.error();
        ASSERT_TRUE(expected) << expected.error();

        const auto read = media::vk::read(device(), *premultiplied);
        ASSERT_TRUE(read) << read.error();
        EXPECT_TRUE(std::ranges::equal(read->bytes(), expected->bytes()));

        EXPECT_TRUE(has_error(media::vk::decode<media::png>(device(), turned),
                              media::error_code::unknown_format, "not a png"));
        EXPECT_TRUE(
            has_error(media::vk::decode<media::jpeg>(device(), turned, {.decode = {.max_pixels = 10}}),
                      media::error_code::limit_exceeded));
        EXPECT_TRUE(has_error(media::vk::load<media::jpeg>(device(), scratch() / "absent.jpg"),
                              std::errc::no_such_file_or_directory, "absent.jpg"));
    }

    TEST_F(media_vk, generates_mipmaps_and_reads_any_level) {
        const auto left = std::array{std::byte{200}, std::byte{40}, std::byte{10}, std::byte{255}};
        const auto right = std::array{std::byte{10}, std::byte{40}, std::byte{200}, std::byte{255}};
        auto halves = media::image::make({.width = 16, .height = 8, .format = pixel_format::rgba8});
        ASSERT_TRUE(halves) << halves.error();
        for (auto y = 0uz; y < 8uz; y++) {
            for (auto x = 0uz; x < 16uz; x++) {
                std::ranges::copy(x < 8 ? left : right, halves->bytes().subspan(((y * 16) + x) * 4).begin());
            }
        }

        const auto texture =
            media::vk::upload(device(), *halves,
                              {.format = gpu::vk::format::r8g8b8a8_unorm, .mipmaps = true, .name = "halves"});
        ASSERT_TRUE(texture) << texture.error();

        const auto levels = gpu::vk::mip_count(texture->extent());
        const auto average = std::array<std::uint8_t, 4>{105, 40, 105, 255};
        EXPECT_EQ(levels, 5U);
        for (auto mip = std::uint32_t{}; mip < levels; mip++) {
            const auto level = media::vk::read(device(), *texture, {.mip = mip});
            ASSERT_TRUE(level) << level.error();
            EXPECT_EQ(level->width(), std::max(16U >> mip, 1U));
            EXPECT_EQ(level->height(), std::max(8U >> mip, 1U));

            if (level->width() > 1) {
                EXPECT_TRUE(std::ranges::equal(level->bytes().first(4), left)) << mip;
                EXPECT_TRUE(std::ranges::equal(level->bytes().last(4), right)) << mip;
            } else {
                EXPECT_LE(deviation(level->bytes(), std::as_bytes(std::span{average}), false), 1);
            }
        }

        EXPECT_TRUE(has_error(media::vk::read(device(), *texture, {.mip = levels}),
                              media::error_code::invalid_argument,
                              "the texture's mips go up to 4, so it has no mip 5"));

        const auto single = media::vk::upload(device(), *halves);
        ASSERT_TRUE(single) << single.error();
        EXPECT_TRUE(has_error(media::vk::read(device(), *single, {.mip = 1}),
                              media::error_code::invalid_argument,
                              "the texture's mips go up to 0, so it has no mip 1"));
        EXPECT_TRUE(has_error(media::vk::read(device(), *single, {.layer = 1}),
                              media::error_code::invalid_argument,
                              "the texture's layers go up to 0, so it has no layer 1"));
    }

    TEST_F(media_vk, refuses_to_read_what_an_image_cannot_hold) {
        const auto square = gpu::vk::extent{.width = 4, .height = 4};
        const auto refusals = std::to_array<refusal>({
            {
                .options =
                    {
                        .format = gpu::vk::format::r32g32b32a32_sfloat,
                        .extent = square,
                        .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_src,
                        .name = "float",
                    },
                .code = media::error_code::not_supported,
                .mentioned = "blit a float or block-compressed texture into an r8g8b8a8",
            },
            {
                .options =
                    {
                        .format = gpu::vk::format::d32_sfloat,
                        .extent = square,
                        .usage = gpu::vk::image_usage::depth_stencil_attachment |
                                 gpu::vk::image_usage::transfer_src,
                        .name = "depth",
                    },
                .code = media::error_code::not_supported,
                .mentioned = "draw a depth one into such an image",
            },
            {
                .options =
                    {
                        .format = gpu::vk::format::r8g8b8a8_unorm,
                        .extent = {.width = 4, .height = 4, .depth = 4},
                        .usage = gpu::vk::image_usage::sampled | gpu::vk::image_usage::transfer_src,
                        .name = "volume",
                    },
                .code = media::error_code::not_supported,
                .mentioned = "the texture is 3D, 4x4x4",
            },
            {
                .options =
                    {
                        .format = gpu::vk::format::r8g8b8a8_unorm,
                        .extent = square,
                        .usage = gpu::vk::image_usage::color_attachment | gpu::vk::image_usage::transfer_src,
                        .samples = 4,
                        .name = "multisampled",
                    },
                .code = media::error_code::not_supported,
                .mentioned = "the texture has 4 samples per pixel, and rei reads one: resolve it",
            },
            {
                .options =
                    {
                        .format = gpu::vk::format::r8g8b8a8_unorm,
                        .extent = square,
                        .usage = gpu::vk::image_usage::color_attachment,
                        .name = "unreadable",
                    },
                .code = gpu::vk::error_code::invalid_argument,
                .mentioned = "the source needs the transfer_src usage",
            },
        });

        for (const auto& [options, code, mentioned] : refusals) {
            const auto texture = gpu::vk::image::make(device(), options);
            ASSERT_TRUE(texture) << texture.error();
            EXPECT_TRUE(has_error(media::vk::read(device(), *texture), code, mentioned)) << options.name;
        }
    }

    TEST_F(media_vk, saves_and_encodes_what_it_reads_back) {
        const auto source = gradient(pixel_format::rgba8);
        const auto directory = scratch();
        const auto texture = media::vk::upload(device(), source);
        ASSERT_TRUE(texture) << texture.error();

        ASSERT_TRUE(media::vk::save<media::png>(device(), *texture, directory / "texture.png"));
        const auto saved = media::image::load<media::png>(directory / "texture.png");
        ASSERT_TRUE(saved) << saved.error();
        EXPECT_TRUE(std::ranges::equal(saved->bytes(), source.bytes()));
        EXPECT_EQ(saved->color(), media::srgb);

        ASSERT_TRUE(media::vk::save(device(), *texture, directory / "texture.JPG"));
        EXPECT_EQ(media::image_decoder::open(directory / "texture.JPG")->format(), "jpeg");
        EXPECT_TRUE(has_error(media::vk::save(device(), *texture, directory / "texture.bmp"),
                              media::error_code::unknown_format,
                              "none of png, jpeg, avif uses the extension"));
        EXPECT_TRUE(has_error(media::vk::save<media::png>(device(), *texture, directory / "texture.jpg"),
                              media::error_code::unknown_format, "png doesn't use the extension '.jpg'"));

        const auto chosen = media::encoding{media::jpeg{.quality = 50}};
        ASSERT_TRUE(media::vk::save(device(), *texture, directory / "chosen.png", chosen));
        const auto written = detail::read_file(directory / "chosen.png");
        ASSERT_TRUE(written) << written.error();
        EXPECT_EQ(*written, *source.encode(chosen));
        EXPECT_EQ(*media::vk::encode(device(), *texture, media::png{.compression = 9}),
                  *source.encode(media::png{.compression = 9}));

        const auto loaded = media::vk::load(device(), directory / "texture.png");
        ASSERT_TRUE(loaded) << loaded.error();
        EXPECT_EQ(loaded->format(), gpu::vk::format::r8g8b8a8_srgb);

        const auto reloaded = media::vk::read(device(), *loaded);
        ASSERT_TRUE(reloaded) << reloaded.error();
        EXPECT_TRUE(std::ranges::equal(reloaded->bytes(), source.bytes()));

        const auto decoded = media::vk::decode(device(), *written);
        ASSERT_TRUE(decoded) << decoded.error();
        EXPECT_EQ(decoded->extent().width, source.width());

        const auto text = std::as_bytes(std::span{std::string_view{"not an image at all"}});
        EXPECT_TRUE(has_error(media::vk::decode(device(), text), media::error_code::unknown_format,
                              "none of png, jpeg, avif recognises it"));
        EXPECT_TRUE(has_error(media::vk::load(device(), directory / "absent.png"),
                              std::errc::no_such_file_or_directory, "absent.png"));
    }

    TEST_F(media_vk, loads_from_several_threads_at_once) {
        const auto png = gradient(pixel_format::rgba8).encode(media::png{});
        const auto jpeg = blocks(pixel_format::rgb8).encode(media::jpeg{});
        ASSERT_TRUE(png) << png.error();
        ASSERT_TRUE(jpeg) << jpeg.error();

        const auto expected = std::array{
            media::image::decode(*png, {.storage = pixel_format::rgba8}),
            media::image::decode(*jpeg, {.storage = pixel_format::rgba8}),
        };
        ASSERT_TRUE(expected[0] && expected[1]);

        auto mismatches = std::atomic<std::uint32_t>{};
        auto workers = std::vector<std::thread>{};
        for (auto worker = 0uz; worker < 8uz; worker++) {
            workers.emplace_back([&, worker] -> void {
                for (auto load = 0uz; load < 4uz; load++) {
                    const auto which = (worker + load) % 2;
                    const auto read = media::vk::decode(device(), which == 0 ? *png : *jpeg)
                                          .and_then([&](const gpu::vk::image& texture)
                                                        -> std::expected<media::image, rei::error> {
                                              return media::vk::read(device(), texture);
                                          });
                    if (!read || !std::ranges::equal(read->bytes(), expected[which]->bytes())) {
                        mismatches++;
                    }
                }
            });
        }
        for (auto& worker : workers) {
            worker.join();
        }

        EXPECT_EQ(mismatches.load(), 0U);
    }
} // namespace rei::media::tests
