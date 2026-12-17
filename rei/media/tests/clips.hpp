#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/media/tests/support.hpp"
#include "rei/media/video/core.hpp"
#include "rei/media/video/matroska.hpp"
#include "rei/media/video/mp4.hpp"

namespace rei::media::tests {
    struct clip {
        media::video_stream video;
        std::vector<media::packet> packets;
    };

    struct element {
        std::string name;
        std::vector<std::size_t> indices;
        std::int64_t value{};
    };

    struct coded_size {
        std::uint32_t width{};
        std::uint32_t height{};
        std::uint32_t upscaled{};
        std::uint32_t columns{};
        std::uint32_t rows{};
    };

    struct unit {
        std::string type;
        std::vector<element> elements;
        std::optional<coded_size> size;
    };

    struct trace {
        std::vector<unit> extradata;
        std::vector<std::vector<unit>> packets;
    };

    inline auto read_clip(std::string_view file) -> clip {
        auto opened = video_of<media::basic_demuxer<media::mp4, media::matroska>>(fixture(file));
        EXPECT_TRUE(opened) << opened.error();
        if (!opened) {
            return {};
        }

        auto read = clip{.video = opened->stream(), .packets = {}};
        while (true) {
            auto packet = opened->read();
            EXPECT_TRUE(packet) << packet.error();
            if (!packet || !*packet) {
                return read;
            }

            read.packets.push_back(std::move(**packet));
        }
    }

    inline auto read_trace(std::string_view name) -> trace {
        auto lines = std::ifstream{fixture(std::string{name} + ".headers")};
        auto read = trace{};
        auto in_extradata = false;
        const auto units = [&] -> std::vector<unit>& {
            return in_extradata ? read.extradata : read.packets.back();
        };

        for (auto line = std::string{}; std::getline(lines, line);) {
            auto words = std::istringstream{line};
            auto first = std::string{};
            words >> first;
            if (first == "extradata") {
                in_extradata = true;
            } else if (first == "packet") {
                in_extradata = false;
                read.packets.emplace_back();
            } else if (first == "obu" || first == "unit") {
                auto type = std::string{};
                words >> type;
                units().push_back({.type = type, .elements = {}});
            } else if (first == "size") {
                std::ranges::replace(line, 'x', ' ');
                auto numbers = std::istringstream{line};
                auto size = coded_size{};
                auto label = std::string{};
                auto render = std::uint32_t{};
                numbers >> label >> size.width >> size.height >> label >> size.upscaled >> label >> render >>
                    render >> label >> size.rows >> label >> size.columns;
                units().back().size = size;
            } else {
                auto parsed = element{.name = first.substr(0, first.find('[')), .indices = {}};
                for (auto bracket = first.find('['); bracket != std::string::npos;
                     bracket = first.find('[', bracket + 1)) {
                    parsed.indices.push_back(std::stoul(first.substr(bracket + 1)));
                }

                words >> parsed.value;
                units().back().elements.push_back(std::move(parsed));
            }
        }

        return read;
    }

    inline auto value_of(const unit& coded_unit, std::string_view name, std::size_t index = 0)
        -> std::optional<std::int64_t> {
        const auto found = std::ranges::find_if(coded_unit.elements, [&](const element& coded) -> bool {
            return coded.name == name && (coded.indices.empty() || coded.indices[0] == index);
        });
        return found == coded_unit.elements.end() ? std::nullopt : std::optional{found->value};
    }

    inline auto bytes_from(std::initializer_list<std::uint8_t> values) -> std::vector<std::byte> {
        return values |
               std::views::transform([](std::uint8_t value) -> std::byte { return std::byte{value}; }) |
               std::ranges::to<std::vector>();
    }

    inline constexpr auto p3_display = media::mastering_display{
        .red = {.x = 0.68, .y = 0.32},
        .green = {.x = 0.265, .y = 0.69},
        .blue = {.x = 0.15, .y = 0.06},
        .white = {.x = 0.3127, .y = 0.329},
        .max_luminance = 1000.0,
        .min_luminance = 0.005,
    };
    inline constexpr auto thousand_nits =
        media::content_light_level{.max_content = 1000, .max_frame_average = 400};

    inline const auto light_level_obu = bytes_from({0x2a, 0x06, 0x01, 0x03, 0xe8, 0x01, 0x90, 0x80});
    inline const auto mastering_obu = bytes_from({
        0x2a, 0x1a, 0x02, 0xae, 0x14, 0x51, 0xec, 0x43, 0xd7, 0xb0, 0xa4, 0x26, 0x66, 0x0f,
        0x5c, 0x50, 0x0d, 0x54, 0x39, 0x00, 0x03, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x52, 0x80,
    });
    inline const auto records_sei = bytes_from({
        0x4e, 0x01, 0x90, 0x04, 0x03, 0xe8, 0x01, 0x90, 0x89, 0x18, 0x33, 0xc2,
        0x86, 0xc4, 0x1d, 0x4c, 0x0b, 0xb8, 0x84, 0xd0, 0x3e, 0x80, 0x3d, 0x13,
        0x40, 0x42, 0x00, 0x98, 0x96, 0x80, 0x00, 0x00, 0x03, 0x00, 0x32, 0x80,
    });

    inline auto avc_sets(std::span<const std::byte> record) -> std::vector<std::byte> {
        auto prefixed = std::vector<std::byte>{};
        auto rest = record.subspan(5);
        for (const auto mask : {0x1fU, 0xffU}) {
            const auto count = std::to_integer<std::uint32_t>(rest[0]) & mask;
            rest = rest.subspan(1);
            for (auto i = 0U; i < count; i++) {
                const auto size =
                    (std::to_integer<std::size_t>(rest[0]) << 8) | std::to_integer<std::size_t>(rest[1]);
                prefixed.append_range(std::array{std::byte{}, std::byte{}, rest[0], rest[1]});
                prefixed.append_range(rest.subspan(2, size));
                rest = rest.subspan(2 + size);
            }
        }

        return prefixed;
    }

    inline auto hevc_sets(std::span<const std::byte> record) -> std::vector<std::byte> {
        auto prefixed = std::vector<std::byte>{};
        auto rest = record.subspan(23);
        for (auto array = 0U; array < std::to_integer<std::uint32_t>(record[22]); array++) {
            const auto type = std::to_integer<std::uint32_t>(rest[0]) & 0x3f;
            const auto count =
                (std::to_integer<std::size_t>(rest[1]) << 8) | std::to_integer<std::size_t>(rest[2]);
            rest = rest.subspan(3);
            for (auto i = 0uz; i < count; i++) {
                const auto size =
                    (std::to_integer<std::size_t>(rest[0]) << 8) | std::to_integer<std::size_t>(rest[1]);
                if (type >= 32 && type <= 34) {
                    prefixed.append_range(std::array{std::byte{}, std::byte{}, rest[0], rest[1]});
                    prefixed.append_range(rest.subspan(2, size));
                }
                rest = rest.subspan(2 + size);
            }
        }

        return prefixed;
    }

    inline auto joined(std::initializer_list<std::span<const std::byte>> parts) -> media::packet {
        auto packet = media::packet{};
        for (const auto part : parts) {
            packet.data.append_range(part);
        }

        return packet;
    }
    template <typename DecoderType>
    auto decoded(DecoderType& decoder, std::span<const media::packet> packets)
        -> std::vector<decltype(decoder.flush())> {
        auto all = std::vector<decltype(decoder.flush())>{};
        for (const auto& packet : packets) {
            auto made = decoder.decode(packet);
            EXPECT_TRUE(made) << made.error();
            all.push_back(std::move(made).value_or(decltype(decoder.flush()){}));
        }
        all.push_back(decoder.flush());

        return all;
    }

    template <typename PicturesType>
    auto shown_times(const std::vector<PicturesType>& results, std::span<const media::packet> packets)
        -> std::vector<media::ticks> {
        auto owners = std::array<std::optional<media::ticks>, 17>{};
        auto times = std::vector<media::ticks>{};
        for (auto i = 0uz; i < results.size(); i++) {
            for (const auto& picture : results[i]) {
                if (picture.decode) {
                    owners.at(picture.slot) = packets[i].time;
                }
                if (picture.shown) {
                    times.push_back(owners.at(picture.slot).value_or(-1));
                }
            }
        }

        return times;
    }

    inline auto length_prefixed(std::span<const std::byte> unit) -> std::vector<std::byte> {
        auto prefixed = bytes_from({
            0,
            0,
            static_cast<std::uint8_t>(unit.size() >> 8),
            static_cast<std::uint8_t>(unit.size() & 0xff),
        });
        prefixed.append_range(unit);
        return prefixed;
    }

    class bit_writer {
      private:
        std::vector<bool> m_bits;

      public:
        auto bits(std::uint32_t value, std::uint32_t count) -> bit_writer& {
            for (auto i = count; i > 0; i--) {
                m_bits.push_back(((value >> (i - 1)) & 1) != 0);
            }

            return *this;
        }

        auto golomb(std::uint32_t value) -> bit_writer& {
            const auto width = static_cast<std::uint32_t>(std::bit_width(value + 1)) - 1;
            return bits(0, width).bits(value + 1, width + 1);
        }

        auto nal() -> std::vector<std::byte> {
            bits(1, 1);
            while (m_bits.size() % 8 != 0) {
                m_bits.push_back(false);
            }

            auto bytes = std::vector<std::byte>{};
            auto zeros = 0uz;
            for (auto i = 0uz; i < m_bits.size(); i += 8) {
                auto value = std::uint32_t{};
                for (auto j = 0uz; j < 8; j++) {
                    value = (value << 1) | (m_bits[i + j] ? 1U : 0U);
                }
                if (zeros >= 2 && value <= 3) {
                    bytes.push_back(std::byte{0x03});
                    zeros = 0;
                }

                zeros = value == 0 ? zeros + 1 : 0;
                bytes.push_back(static_cast<std::byte>(value));
            }

            return bytes;
        }
    };

    struct tap {
        std::size_t near;
        std::size_t far;
        double near_weight;
        double far_weight;
    };

    inline auto sited_rgba(const media::frame& planes, media::chroma_siting siting)
        -> std::vector<std::byte> {
        const auto& info = planes.info();
        const auto deep = info.format != media::frame_format::nv12;
        const auto sample = [&](const media::frame_plane& plane, std::size_t row,
                                std::size_t index) -> double {
            const auto bytes = plane.data.subspan(row * plane.stride);
            if (!deep) {
                return std::to_integer<std::uint32_t>(bytes[index]);
            }
            return (std::to_integer<std::uint32_t>(bytes[index * 2]) |
                    (std::to_integer<std::uint32_t>(bytes[(index * 2) + 1]) << 8U)) >>
                   6U;
        };
        const auto tap_of = [](std::size_t place, std::size_t last, std::uint32_t sited) -> tap {
            const auto own = place / 2;
            const auto odd = place % 2 == 1;
            const auto next = std::min(own + 1, last);
            const auto previous = own == 0 ? own : own - 1;
            if (sited == 0) {
                return {.near = own, .far = odd ? next : previous, .near_weight = 0.75, .far_weight = 0.25};
            }
            if ((sited == 1) == odd) {
                return {.near = own, .far = odd ? next : previous, .near_weight = 0.5, .far_weight = 0.5};
            }
            return {.near = own, .far = own, .near_weight = 1.0, .far_weight = 0.0};
        };
        const auto across =
            siting == media::chroma_siting::left || siting == media::chroma_siting::top_left ||
                    siting == media::chroma_siting::bottom_left || siting == media::chroma_siting::unspecified
                ? 1U
                : 0U;
        auto down = 0U;
        if (siting == media::chroma_siting::top_left || siting == media::chroma_siting::top) {
            down = 1U;
        } else if (siting == media::chroma_siting::bottom_left || siting == media::chroma_siting::bottom) {
            down = 2U;
        }

        auto weights = std::pair{0.299, 0.114};
        if (info.matrix == media::matrix::bt709) {
            weights = {0.2126, 0.0722};
        } else if (info.matrix == media::matrix::bt2020) {
            weights = {0.2627, 0.0593};
        }
        const auto [red_weight, blue_weight] = weights;
        const auto scale = deep ? 4.0 : 1.0;
        const auto top = deep ? 65535.0 : 255.0;
        const auto luma = planes.luma();
        const auto chroma = planes.chroma();
        auto pixels = std::vector<std::byte>{};
        const auto put = [&](double value) -> void {
            const auto code =
                static_cast<std::uint32_t>(std::floor((std::clamp(value, 0.0, 1.0) * top) + 0.5));
            pixels.push_back(static_cast<std::byte>(code & 0xffU));
            if (deep) {
                pixels.push_back(static_cast<std::byte>(code >> 8U));
            }
        };
        for (auto row = 0uz; row < info.height; row++) {
            const auto rows = tap_of(row, (info.height - 1) / 2, down);
            for (auto column = 0uz; column < info.width; column++) {
                const auto columns = tap_of(column, (info.width - 1) / 2, across);
                const auto mixed = [&](std::size_t component) -> double {
                    const auto chroma_at = [&](std::size_t line, std::size_t index) -> double {
                        return sample(chroma, line, (index * 2) + component);
                    };
                    return (rows.near_weight * ((columns.near_weight * chroma_at(rows.near, columns.near)) +
                                                (columns.far_weight * chroma_at(rows.near, columns.far)))) +
                           (rows.far_weight * ((columns.near_weight * chroma_at(rows.far, columns.near)) +
                                               (columns.far_weight * chroma_at(rows.far, columns.far))));
                };
                const auto level = (sample(luma, row, column) - (16.0 * scale)) / (219.0 * scale);
                const auto blue = (mixed(0) - (128.0 * scale)) / (224.0 * scale);
                const auto red = (mixed(1) - (128.0 * scale)) / (224.0 * scale);
                const auto red_value = level + (2.0 * (1.0 - red_weight) * red);
                const auto blue_value = level + (2.0 * (1.0 - blue_weight) * blue);
                put(red_value);
                put((level - (red_weight * red_value) - (blue_weight * blue_value)) /
                    (1.0 - red_weight - blue_weight));
                put(blue_value);
                put(1.0);
            }
        }

        return pixels;
    }
} // namespace rei::media::tests
