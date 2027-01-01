#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <initializer_list>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/media/image/core.hpp"

namespace rei::media::tests {
    inline constexpr auto every_format = std::to_array({
        media::pixel_format::gray8,
        media::pixel_format::gray_alpha8,
        media::pixel_format::rgb8,
        media::pixel_format::rgba8,
        media::pixel_format::bgra8,
        media::pixel_format::gray16,
        media::pixel_format::gray_alpha16,
        media::pixel_format::rgb16,
        media::pixel_format::rgba16,
    });

    template <typename ValueType, typename CodeType>
    auto has_error(const std::expected<ValueType, rei::error>& result, CodeType expected,
                   std::string_view mentioned = {}) -> testing::AssertionResult {
        if (result) {
            return testing::AssertionFailure() << "operation succeeded";
        }
        if (result.error().code() != expected || !result.error().detail().contains(mentioned)) {
            return testing::AssertionFailure() << "unexpected error " << result.error();
        }

        return testing::AssertionSuccess();
    }

    template <typename DemuxerType>
    [[nodiscard]] auto video_of(const std::filesystem::path& file)
        -> std::expected<typename DemuxerType::video_track, rei::error> {
        return DemuxerType::open(file).and_then(
            [](const DemuxerType& opened) -> std::expected<typename DemuxerType::video_track, rei::error> {
                return opened.video();
            });
    }

    template <typename SampleType> auto samples(std::span<const std::byte> bytes) -> std::vector<SampleType> {
        auto values = std::vector<SampleType>(bytes.size() / sizeof(SampleType));
        std::ranges::copy(bytes.first(values.size() * sizeof(SampleType)),
                          std::as_writable_bytes(std::span{values}).begin());

        return values;
    }

    template <typename SampleType>
    auto image_of(const media::image_info& info, std::initializer_list<SampleType> values) -> media::image {
        auto made = media::image::make(info);
        EXPECT_TRUE(made) << made.error();
        EXPECT_EQ(values.size() * sizeof(SampleType), made->bytes().size());
        std::ranges::copy(std::as_bytes(std::span{values.begin(), values.size()}), made->bytes().begin());

        return *std::move(made);
    }

    struct turn {
        media::orientation orientation;
        std::uint32_t width;
        std::vector<std::uint8_t> values;
    };

    inline const auto turns = std::to_array<turn>({
        {.orientation = media::orientation::upright, .width = 3, .values = {1, 2, 3, 4, 5, 6}},
        {.orientation = media::orientation::mirrored, .width = 3, .values = {3, 2, 1, 6, 5, 4}},
        {.orientation = media::orientation::rotated_180, .width = 3, .values = {6, 5, 4, 3, 2, 1}},
        {.orientation = media::orientation::flipped, .width = 3, .values = {4, 5, 6, 1, 2, 3}},
        {.orientation = media::orientation::transposed, .width = 2, .values = {1, 4, 2, 5, 3, 6}},
        {.orientation = media::orientation::rotated_90, .width = 2, .values = {4, 1, 5, 2, 6, 3}},
        {.orientation = media::orientation::transversed, .width = 2, .values = {6, 3, 5, 2, 4, 1}},
        {.orientation = media::orientation::rotated_270, .width = 2, .values = {3, 6, 2, 5, 1, 4}},
    });

    inline auto deviation(std::span<const std::byte> left, std::span<const std::byte> right, bool wide)
        -> std::int32_t {
        auto furthest = std::int32_t{};
        if (wide) {
            const auto first = samples<std::uint16_t>(left);
            const auto second = samples<std::uint16_t>(right);
            for (auto i = 0uz; i < first.size(); i++) {
                furthest = std::max(furthest, std::abs(std::int32_t{first[i]} - std::int32_t{second[i]}));
            }
        } else {
            for (auto i = 0uz; i < left.size(); i++) {
                furthest = std::max(furthest, std::abs(std::to_integer<std::int32_t>(left[i]) -
                                                       std::to_integer<std::int32_t>(right[i])));
            }
        }

        return furthest;
    }

    inline auto gradient(media::pixel_format format) -> media::image {
        auto made = media::image::make({.width = 16, .height = 16, .format = media::pixel_format::rgba16});
        EXPECT_TRUE(made) << made.error();

        auto values = std::vector<std::uint16_t>{};
        for (auto y = std::uint16_t{}; y < 16; y++) {
            for (auto x = std::uint16_t{}; x < 16; x++) {
                values.append_range(std::array<std::uint16_t, 4>{
                    static_cast<std::uint16_t>(x * 4000),
                    static_cast<std::uint16_t>(y * 4000),
                    static_cast<std::uint16_t>(30000 + (x * 1000) - (y * 800)),
                    static_cast<std::uint16_t>(65535 - (x * y * 200)),
                });
            }
        }

        std::ranges::copy(std::as_bytes(std::span{values}), made->bytes().begin());
        return made->convert(format);
    }

    inline auto blocks(media::pixel_format format) -> media::image {
        auto made = media::image::make({.width = 24, .height = 16, .format = media::pixel_format::gray8});
        EXPECT_TRUE(made) << made.error();
        for (auto y = 0uz; y < 16uz; y++) {
            for (auto x = 0uz; x < 24uz; x++) {
                made->bytes()[(y * 24) + x] =
                    static_cast<std::byte>(20 + (35 * (((y / 8) * 3) + (x / 8) + 1)));
            }
        }

        return made->convert(format);
    }

    inline auto block_values(const media::image& image) -> std::vector<std::uint8_t> {
        const auto gray = image.convert(media::pixel_format::gray8);
        auto values = std::vector<std::uint8_t>{};
        for (auto y = 4uz; y < gray.height(); y += 8) {
            for (auto x = 4uz; x < gray.width(); x += 8) {
                const auto value = std::to_integer<std::int32_t>(gray.bytes()[(y * gray.width()) + x]);
                values.push_back(static_cast<std::uint8_t>(std::clamp((value - 20 + 17) / 35, 1, 6)));
            }
        }

        return values;
    }

    inline auto with_segment(std::span<const std::byte> file, std::uint8_t marker,
                             std::span<const std::byte> payload) -> std::vector<std::byte> {
        const auto length = payload.size() + 2;
        auto spliced = file.first(2) | std::ranges::to<std::vector>();
        spliced.append_range(std::array{
            std::byte{0xff},
            std::byte{marker},
            static_cast<std::byte>(length >> 8),
            static_cast<std::byte>(length & 0xff),
        });
        spliced.append_range(payload);
        spliced.append_range(file.subspan(2));

        return spliced;
    }

    inline auto exif(std::span<const std::uint8_t> tiff) -> std::vector<std::byte> {
        auto block =
            std::as_bytes(std::span{std::string_view{"Exif\0\0", 6}}) | std::ranges::to<std::vector>();
        block.append_range(std::as_bytes(tiff));
        return block;
    }

    inline auto tiff(std::uint8_t orientation, bool little) -> std::vector<std::uint8_t> {
        if (little) {
            return {
                'I', 'I', 42, 0, 8, 0,           0, 0, 1, 0, 0x12, 0x01, 3,
                0,   1,   0,  0, 0, orientation, 0, 0, 0, 0, 0,    0,    0,
            };
        }

        return {
            'M', 'M', 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, orientation, 0, 0, 0, 0, 0, 0,
        };
    }

    inline constexpr auto has_value = [](const auto& held) -> bool { return held.has_value(); };

    inline auto has_prefix(std::span<const std::byte> bytes, std::span<const std::byte> prefix) -> bool {
        return bytes.size() >= prefix.size() && std::ranges::equal(bytes.first(prefix.size()), prefix);
    }

    inline auto has_suffix(std::span<const std::byte> bytes, std::span<const std::byte> suffix) -> bool {
        return bytes.size() >= suffix.size() && std::ranges::equal(bytes.last(suffix.size()), suffix);
    }

    inline auto beside(const char* variable, std::string_view name) -> std::filesystem::path {
        const auto* const anchor = std::getenv(variable);
        EXPECT_NE(anchor, nullptr) << variable << " should name one of the fixtures";
        return anchor == nullptr ? std::filesystem::path{name}
                                 : std::filesystem::path{anchor}.parent_path() / name;
    }

    inline auto fixture(std::string_view name) -> std::filesystem::path {
        return beside("REI_MEDIA_VIDEO_FIXTURES", name);
    }

    inline auto sound_fixture(std::string_view name) -> std::filesystem::path {
        return beside("REI_MEDIA_AUDIO_FIXTURES", name);
    }

    inline auto scratch() -> std::filesystem::path {
        const auto* const directory = std::getenv("TEST_TMPDIR");
        return directory != nullptr ? std::filesystem::path{directory}
                                    : std::filesystem::temp_directory_path();
    }
} // namespace rei::media::tests
