#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/image/core.hpp"
#include "rei/media/image/png.hpp"
#include "rei/media/tests/support.hpp"

namespace elsewhere {
    namespace media = rei::media;

    constexpr auto magic = std::string_view{"RAW!"};

    auto raw_file(const media::image_info& info, media::orientation orientation,
                  std::span<const std::byte> pixels) -> std::vector<std::byte> {
        auto file = std::as_bytes(std::span{magic}) | std::ranges::to<std::vector>();
        file.append_range(std::array{
            static_cast<std::byte>(info.width),
            static_cast<std::byte>(info.height),
            static_cast<std::byte>(info.format),
            static_cast<std::byte>(orientation),
        });
        file.append_range(pixels);

        return file;
    }

    struct raw {
        class decoder {
          private:
            media::image_info m_info;
            media::orientation m_orientation;
            std::span<const std::byte> m_pixels;

          public:
            decoder(const media::image_info& info, media::orientation orientation,
                    std::span<const std::byte> pixels) noexcept
                : m_info(info), m_orientation(orientation), m_pixels(pixels) {}

            [[nodiscard]] auto info() const noexcept -> const media::image_info& { return m_info; }

            [[nodiscard]] auto metadata() const noexcept -> media::image_metadata {
                return {.orientation = m_orientation};
            }

            [[nodiscard]] auto accepts(media::pixel_format format,
                                       [[maybe_unused]] media::alpha_mode alpha) const noexcept -> bool {
                return format == m_info.format ||
                       (format == media::pixel_format::gray16 && m_info.format == media::pixel_format::gray8);
            }

            auto read(media::pixels destination) -> std::expected<void, rei::error> {
                if (!accepts(destination.info.format, destination.info.alpha) ||
                    destination.info.width != m_info.width || destination.info.height != m_info.height) {
                    return std::unexpected(
                        rei::error{media::error_code::invalid_argument, "raw writes its own layout only"});
                }

                const auto row = m_info.row_bytes();
                const auto stride = destination.stride.value_or(destination.info.row_bytes());
                for (auto y = std::uint32_t{}; y < m_info.height; y++) {
                    const auto source = m_pixels.subspan(y * row, row);
                    const auto target = destination.data.subspan(y * stride);
                    if (destination.info.format == m_info.format) {
                        std::ranges::copy(source, target.begin());
                        continue;
                    }

                    for (auto x = 0uz; x < source.size(); x++) {
                        const auto shifted =
                            static_cast<std::uint16_t>(std::to_integer<std::uint16_t>(source[x]) << 8);
                        std::ranges::copy(std::bit_cast<std::array<std::byte, 2>>(shifted),
                                          target.subspan(x * 2).begin());
                    }
                }

                return {};
            }
        };

        [[nodiscard]] static auto name() noexcept -> std::string_view { return "raw"; }

        [[nodiscard]] static auto matches(std::span<const std::byte> data) noexcept -> bool {
            return data.size() >= 8 && std::ranges::equal(data.first(4), std::as_bytes(std::span{magic}));
        }

        [[nodiscard]] static auto open(std::span<const std::byte> data,
                                       [[maybe_unused]] const media::decode_options& options)
            -> std::expected<raw::decoder, rei::error> {
            const auto info = media::image_info{
                .width = std::to_integer<std::uint32_t>(data[4]),
                .height = std::to_integer<std::uint32_t>(data[5]),
                .format = static_cast<media::pixel_format>(data[6]),
            };
            const auto pixels = data.subspan(8);
            if (pixels.size() < info.size_bytes()) {
                return std::unexpected(rei::error{media::error_code::truncated, "the raw file ends early"});
            }

            return raw::decoder{info, static_cast<media::orientation>(data[7]),
                                pixels.first(info.size_bytes())};
        }
    };

    struct dump {
        [[nodiscard]] static auto name() noexcept -> std::string_view { return "dump"; }

        [[nodiscard]] static auto extensions() noexcept -> std::span<const std::string_view> {
            static constexpr auto known = std::to_array<std::string_view>({".raw"});
            return known;
        }

        [[nodiscard]] static auto encode(media::const_pixels source)
            -> std::expected<std::vector<std::byte>, rei::error> {
            auto packed = std::vector<std::byte>(source.info.size_bytes());
            if (auto converted = media::convert(source, {.info = source.info, .data = packed}); !converted) {
                return std::unexpected(converted.error());
            }

            return raw_file(source.info, media::orientation::upright, packed);
        }
    };
} // namespace elsewhere

namespace rei::media::tests {
    namespace {
        using media::pixel_format;

        static_assert(media::readable_image_format<elsewhere::raw> &&
                      !media::writable_image_format<elsewhere::raw>);
        static_assert(media::writable_image_format<elsewhere::dump> &&
                      !media::readable_image_format<elsewhere::dump>);
        static_assert(media::readable_image_format<media::png> && media::writable_image_format<media::png>);
        static_assert(media::image_encoding<std::variant<media::png, elsewhere::dump>>);
        static_assert(!media::image_encoding<std::variant<media::png, int>> && !media::image_encoding<int>);
        static_assert(std::copyable<media::image>);
        static_assert(std::movable<media::basic_image_decoder<elsewhere::raw>> &&
                      !std::copyable<media::basic_image_decoder<elsewhere::raw>>);

        constexpr auto with_alpha = std::to_array({
            pixel_format::gray_alpha8,
            pixel_format::rgba8,
            pixel_format::bgra8,
            pixel_format::gray_alpha16,
            pixel_format::rgba16,
        });

        constexpr auto stored = std::to_array<std::uint8_t>({1, 2, 3, 4, 5, 6});

        auto stored_file(media::orientation orientation) -> std::vector<std::byte> {
            return elsewhere::raw_file({.width = 3, .height = 2, .format = pixel_format::gray8}, orientation,
                                       std::as_bytes(std::span{stored}));
        }
    } // namespace

    TEST(media_convert, takes_every_pair_of_formats_and_keeps_white_black_and_missing_alpha_opaque) {
        for (const auto from : every_format) {
            auto source = media::image::make({.width = 2, .height = 1, .format = from});
            ASSERT_TRUE(source);
            std::ranges::fill(source->bytes().first(source->bytes().size() / 2), std::byte{0xff});

            for (const auto to : every_format) {
                const auto middle = source->convert(to);
                const auto widest = middle.convert(pixel_format::rgba16);
                const auto clear =
                    std::ranges::contains(with_alpha, from) && std::ranges::contains(with_alpha, to);

                EXPECT_EQ(middle.format(), to);
                EXPECT_EQ(samples<std::uint16_t>(widest.bytes()),
                          (std::vector<std::uint16_t>{65535, 65535, 65535, 65535, 0, 0, 0,
                                                      static_cast<std::uint16_t>(clear ? 0 : 65535)}))
                    << static_cast<int>(from) << " to " << static_cast<int>(to);
            }
        }
    }

    TEST(media_convert, repeats_gray_weighs_rgb_by_rec_709_scales_depth_and_reweighs_alpha) {
        const auto gray =
            image_of<std::uint8_t>({.width = 1, .height = 1, .format = pixel_format::gray8}, {100});
        EXPECT_EQ(samples<std::uint8_t>(gray.convert(pixel_format::rgb8).bytes()),
                  (std::vector<std::uint8_t>{100, 100, 100}));
        EXPECT_EQ(samples<std::uint16_t>(gray.convert(pixel_format::rgba16).bytes()),
                  (std::vector<std::uint16_t>{25700, 25700, 25700, 65535}));

        const auto primaries = image_of<std::uint8_t>({.width = 3, .height = 1, .format = pixel_format::rgb8},
                                                      {255, 0, 0, 0, 255, 0, 0, 0, 255});
        EXPECT_EQ(samples<std::uint8_t>(primaries.convert(pixel_format::gray8).bytes()),
                  (std::vector<std::uint8_t>{54, 182, 18}));

        const auto deep = image_of<std::uint16_t>({.width = 1, .height = 1, .format = pixel_format::rgba16},
                                                  {0x1234, 0x00ff, 0xff00, 0x8000});
        EXPECT_EQ(samples<std::uint8_t>(deep.convert(pixel_format::rgba8).bytes()),
                  (std::vector<std::uint8_t>{18, 1, 254, 128}));
        EXPECT_EQ(samples<std::uint8_t>(deep.convert(pixel_format::bgra8).bytes()),
                  (std::vector<std::uint8_t>{254, 1, 18, 128}));

        const auto swapped =
            image_of<std::uint8_t>({.width = 1, .height = 1, .format = pixel_format::bgra8}, {3, 2, 1, 4});
        EXPECT_EQ(samples<std::uint8_t>(swapped.convert(pixel_format::rgb8).bytes()),
                  (std::vector<std::uint8_t>{1, 2, 3}));
        EXPECT_EQ(samples<std::uint8_t>(swapped.convert(pixel_format::gray_alpha8).bytes()),
                  (std::vector<std::uint8_t>{2, 4}));

        const auto straight = image_of<std::uint8_t>({.width = 2, .height = 1, .format = pixel_format::rgba8},
                                                     {200, 100, 50, 128, 9, 9, 9, 0});
        auto premultiplied = media::image::make({
            .width = 2,
            .height = 1,
            .format = pixel_format::rgba8,
            .alpha = media::alpha_mode::premultiplied,
        });
        ASSERT_TRUE(premultiplied);
        ASSERT_TRUE(media::convert(straight, premultiplied->pixels()));
        EXPECT_EQ(samples<std::uint8_t>(premultiplied->bytes()),
                  (std::vector<std::uint8_t>{100, 50, 25, 128, 0, 0, 0, 0}));

        auto back = media::image::make({.width = 2, .height = 1, .format = pixel_format::rgba8});
        ASSERT_TRUE(back);
        ASSERT_TRUE(media::convert(*premultiplied, back->pixels()));
        EXPECT_EQ(samples<std::uint8_t>(back->bytes()),
                  (std::vector<std::uint8_t>{199, 100, 50, 128, 0, 0, 0, 0}));

        auto opaque = media::image::make({
            .width = 2,
            .height = 1,
            .format = pixel_format::rgb8,
            .alpha = media::alpha_mode::premultiplied,
        });
        ASSERT_TRUE(opaque);
        ASSERT_TRUE(media::convert(straight, opaque->pixels()));
        EXPECT_EQ(samples<std::uint8_t>(opaque->bytes()), (std::vector<std::uint8_t>{200, 100, 50, 9, 9, 9}));
    }

    TEST(media_convert, honours_strides_on_both_sides_and_refuses_what_doesnt_fit) {
        auto source = std::to_array<std::uint8_t>({1, 2, 3, 4, 5, 6, 0xee, 0xee, 7, 8, 9, 10, 11, 12});
        auto destination = std::vector<std::uint8_t>(18, 0xab);
        const auto from = media::const_pixels{
            .info = {.width = 2, .height = 2, .format = pixel_format::rgb8},
            .data = std::as_bytes(std::span{source}),
            .stride = 8,
        };
        const auto to = media::pixels{
            .info = {.width = 2, .height = 2, .format = pixel_format::rgba8},
            .data = std::as_writable_bytes(std::span{destination}),
            .stride = 10,
        };

        ASSERT_TRUE(media::convert(from, to));
        EXPECT_EQ(destination, (std::vector<std::uint8_t>{1, 2, 3, 255, 4, 5, 6, 255, 0xab, 0xab, 7, 8, 9,
                                                          255, 10, 11, 12, 255}));

        auto shorter = to;
        shorter.info.height = 1;
        EXPECT_TRUE(has_error(media::convert(from, shorter), media::error_code::invalid_argument,
                              "the source is 2x2 and the destination 2x1"));

        auto small = to;
        small.data = small.data.first(17);
        EXPECT_TRUE(has_error(media::convert(from, small), media::error_code::invalid_argument,
                              "the destination has 17 bytes, its 2x2 pixels need 18"));

        auto narrow = to;
        narrow.stride = 7;
        EXPECT_TRUE(has_error(media::convert(from, narrow), media::error_code::invalid_argument,
                              "the destination's stride of 7 bytes is shorter than its rows of 8 bytes"));
    }

    TEST(media_image, owns_its_pixels_as_a_copyable_value) {
        auto made = media::image::make(
            {.width = 3, .height = 2, .format = pixel_format::rgb16, .color = media::display_p3});
        ASSERT_TRUE(made);
        EXPECT_EQ(made->bytes().size(), 36uz);
        EXPECT_TRUE(
            std::ranges::all_of(made->bytes(), [](std::byte value) -> bool { return value == std::byte{}; }));

        EXPECT_TRUE(has_error(media::image::make({.width = 0, .height = 5}),
                              media::error_code::invalid_argument, "0x5 pixels holds nothing"));
        EXPECT_TRUE(has_error(
            media::image::make({.width = 0xffffffff, .height = 0xffffffff, .format = pixel_format::rgba16}),
            media::error_code::invalid_argument, "doesn't fit in memory"));

        made->bytes()[0] = std::byte{7};
        made->icc({std::byte{1}, std::byte{2}});

        auto copy = *made;
        copy.bytes()[0] = std::byte{9};
        copy.icc({});
        EXPECT_EQ(made->bytes()[0], std::byte{7});
        EXPECT_EQ(made->icc().size(), 2uz);
        EXPECT_EQ(static_cast<media::const_pixels>(*made).icc.size(), 2uz);

        auto moved = std::move(copy);
        EXPECT_EQ(moved.bytes()[0], std::byte{9});
        EXPECT_EQ(moved.width(), 3U);
        EXPECT_EQ(copy.width(), 0U);
        EXPECT_TRUE(copy.bytes().empty());

        copy = *made;
        EXPECT_EQ(copy.bytes()[0], std::byte{7});

        const auto gray = made->convert(pixel_format::gray8);
        EXPECT_EQ(gray.format(), pixel_format::gray8);
        EXPECT_EQ(gray.bytes().size(), 6uz);
        EXPECT_EQ(gray.color(), media::display_p3);
        EXPECT_EQ(gray.icc().size(), 2uz);
        EXPECT_EQ(made->format(), pixel_format::rgb16);
    }

    TEST(media_image, prints_a_pixel_format_by_its_name) {
        EXPECT_EQ(std::format("{} {:>6}", pixel_format::gray_alpha16, pixel_format::bgra8),
                  "gray_alpha16  bgra8");
    }

    TEST(media_decoder, tries_the_listed_formats_in_order_and_keeps_a_files_bytes_alive) {
        using decoder = media::basic_image_decoder<media::png, elsewhere::raw>;

        const auto file = stored_file(media::orientation::upright);
        const auto image = media::image::decode<elsewhere::raw>(file);
        ASSERT_TRUE(image) << image.error();
        const auto encoded = image->encode(media::png{});
        ASSERT_TRUE(encoded) << encoded.error();

        EXPECT_EQ(decoder::make(file)->format(), "raw");
        EXPECT_EQ(decoder::make(*encoded)->format(), "png");
        EXPECT_TRUE(has_error(decoder::make(std::as_bytes(std::span{stored})),
                              media::error_code::unknown_format, "none of png, raw recognises it"));
        EXPECT_TRUE(has_error(media::basic_image_decoder<media::png>::make(file),
                              media::error_code::unknown_format, "not a png"));
        EXPECT_TRUE(has_error(decoder::make(std::span{file}.first(10)), media::error_code::truncated,
                              "the raw file ends early"));
        EXPECT_TRUE(has_error(decoder::make(file, {.max_pixels = 5}), media::error_code::limit_exceeded,
                              "6 pixels against a limit of 5"));

        const auto path = scratch() / "kept.raw";
        ASSERT_TRUE(image->save(path, elsewhere::dump{}));
        auto opened = decoder::open(path);
        ASSERT_TRUE(opened) << opened.error();

        auto first = std::move(*opened);
        auto second = std::move(*decoder::make(*encoded));
        second = std::move(first);

        auto destination = std::vector<std::uint8_t>(6);
        ASSERT_TRUE(
            second.read({.info = second.info(), .data = std::as_writable_bytes(std::span{destination})}));
        EXPECT_EQ(second.format(), "raw");
        EXPECT_TRUE(std::ranges::equal(destination, stored));

        EXPECT_TRUE(has_error(media::basic_image_decoder<media::png>::open(path),
                              media::error_code::unknown_format, "kept.raw: not a png"));
        EXPECT_TRUE(has_error(decoder::open(scratch() / "missing.raw"), std::errc::no_such_file_or_directory,
                              "missing.raw"));
        EXPECT_TRUE(has_error(second.read({.info = {.width = 2, .height = 3, .format = pixel_format::gray8},
                                           .data = std::as_writable_bytes(std::span{destination})}),
                              media::error_code::invalid_argument, "the destination is 2x3, the image 3x2"));
        EXPECT_TRUE(has_error(second.read({.info = second.info(),
                                           .data = std::as_writable_bytes(std::span{destination}).first(5)}),
                              media::error_code::invalid_argument, "the destination has 5 bytes"));
    }

    TEST(media_decoder, turns_every_orientation_upright_and_has_the_decoder_write_the_layouts_it_accepts) {
        for (const auto& [orientation, width, values] : turns) {
            const auto file = stored_file(orientation);
            const auto turned = media::image::decode<elsewhere::raw>(file);
            ASSERT_TRUE(turned) << turned.error();
            EXPECT_EQ(turned->width(), width);
            EXPECT_EQ(turned->height(), 6 / width);
            EXPECT_EQ(samples<std::uint8_t>(turned->bytes()), values) << static_cast<int>(orientation);

            const auto kept = media::image::decode<elsewhere::raw>(file, {.orient = false});
            ASSERT_TRUE(kept) << kept.error();
            EXPECT_EQ(kept->width(), 3U);
            EXPECT_TRUE(std::ranges::equal(samples<std::uint8_t>(kept->bytes()), stored));

            const auto deep = media::image::decode<elsewhere::raw>(file, {.storage = pixel_format::gray16});
            ASSERT_TRUE(deep) << deep.error();
            EXPECT_TRUE(std::ranges::equal(samples<std::uint16_t>(deep->bytes()), values, {}, {},
                                           [](std::uint8_t value) -> std::int32_t { return value << 8; }))
                << static_cast<int>(orientation);
        }

        const auto turned = stored_file(media::orientation::rotated_90);
        auto decoder = media::basic_image_decoder<elsewhere::raw>::make(turned);
        ASSERT_TRUE(decoder) << decoder.error();
        EXPECT_EQ(decoder->info().width, 2U);
        EXPECT_EQ(decoder->info().height, 3U);
        EXPECT_EQ(decoder->metadata().orientation, media::orientation::rotated_90);

        auto padded = std::vector<std::uint8_t>(34, 0xab);
        ASSERT_TRUE(decoder->read({
            .info = {.width = 2, .height = 3, .format = pixel_format::bgra8},
            .data = std::as_writable_bytes(std::span{padded}),
            .stride = 13,
        }));
        EXPECT_EQ(padded, (std::vector<std::uint8_t>{4, 4, 4, 255, 1, 1, 1, 255, 0xab, 0xab, 0xab, 0xab, 0xab,
                                                     5, 5, 5, 255, 2, 2, 2, 255, 0xab, 0xab, 0xab, 0xab, 0xab,
                                                     6, 6, 6, 255, 3, 3, 3, 255}));

        auto deep = std::vector<std::uint16_t>(8, 0xabab);
        ASSERT_TRUE(decoder->read({
            .info = {.width = 2, .height = 3, .format = pixel_format::gray16},
            .data = std::as_writable_bytes(std::span{deep}),
            .stride = 6,
        }));
        EXPECT_EQ(deep, (std::vector<std::uint16_t>{1024, 256, 0xabab, 1280, 512, 0xabab, 1536, 768}));
    }

    TEST(media_save, picks_a_format_by_extension_or_writes_the_one_given) {
        const auto image = image_of<std::uint8_t>({.width = 2, .height = 1, .format = pixel_format::rgb8},
                                                  {1, 2, 3, 4, 5, 6});
        const auto directory = scratch();
        const auto same = [&](const std::expected<media::image, rei::error>& loaded) -> bool {
            return loaded && std::ranges::equal(loaded->bytes(), image.bytes());
        };

        ASSERT_TRUE((media::save<media::png, elsewhere::dump>(image, directory / "chosen.PNG")));
        EXPECT_TRUE(same(media::image::load<media::png>(directory / "chosen.PNG")));

        ASSERT_TRUE((image.save<media::png, elsewhere::dump>(directory / "chosen.Raw")));
        EXPECT_TRUE(same(media::image::load<elsewhere::raw>(directory / "chosen.Raw")));
        EXPECT_TRUE(has_error(media::image::load<media::png>(directory / "chosen.Raw"),
                              media::error_code::unknown_format, "chosen.Raw: not a png"));

        EXPECT_TRUE(has_error(media::save<media::png, elsewhere::dump>(image, directory / "chosen.bmp"),
                              media::error_code::unknown_format,
                              "chosen.bmp: none of png, dump uses the extension '.bmp'"));
        EXPECT_TRUE(has_error(image.save<media::png>(directory / "chosen"), media::error_code::unknown_format,
                              "png doesn't use the extension ''"));

        ASSERT_TRUE(image.save(directory / "given.raw", media::png{}));
        EXPECT_TRUE(same(media::image::load<media::png>(directory / "given.raw")));

        const auto chosen = std::variant<media::png, elsewhere::dump>{elsewhere::dump{}};
        const auto encoded = image.encode(chosen);
        ASSERT_TRUE(encoded) << encoded.error();
        EXPECT_TRUE(elsewhere::raw::matches(*encoded));
        ASSERT_TRUE(image.save(directory / "variant.png", chosen));
        EXPECT_TRUE(same(media::image::load<elsewhere::raw>(directory / "variant.png")));

        EXPECT_TRUE(has_error(image.save(directory / "failed.png", media::png{.compression = 12}),
                              media::error_code::invalid_argument,
                              "failed.png: png compression goes from 0 to 9, not 12"));
        EXPECT_FALSE(std::filesystem::exists(directory / "failed.png"));
        EXPECT_TRUE(has_error(image.save(directory / "missing" / "unwritten.png", media::png{}),
                              std::errc::no_such_file_or_directory, "unwritten.png"));
    }
} // namespace rei::media::tests
