#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio/aac.hpp"
#include "rei/media/audio/bits.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

namespace {
    namespace media = rei::media;
    namespace detail = rei::media::detail;
    namespace tests = rei::media::tests;

    static_assert(media::audio_codec<media::aac>);

    constexpr auto step = 1.0f / 32'768.0f;

    struct coded {
        media::audio_stream stream;
        std::vector<std::vector<std::byte>> packets;
    };

    auto contents(const std::filesystem::path& path) -> std::vector<std::byte> {
        auto input = std::ifstream{path, std::ios::binary};
        const auto bytes = std::vector<char>{std::istreambuf_iterator<char>{input}, {}};
        return std::as_bytes(std::span{bytes}) | std::ranges::to<std::vector>();
    }

    auto config_of(std::uint32_t object, std::uint32_t rate, std::uint32_t channels)
        -> std::vector<std::byte> {
        auto config = std::vector<std::byte>{};
        auto bits = detail::bit_writer{config};
        if (object >= 32) {
            bits.bits(31, 5);
            bits.bits(object - 32, 6);
        } else {
            bits.bits(object, 5);
        }

        bits.bits(rate, 4);
        bits.bits(channels, 4);
        if (object == 5) {
            bits.bits(rate - 3, 4);
            bits.bits(2, 5);
        }

        bits.bits(0, 3);
        bits.align();
        return config;
    }

    auto sbr_signalled() -> std::vector<std::byte> {
        auto config = std::vector<std::byte>{};
        auto bits = detail::bit_writer{config};
        bits.bits(2, 5);
        bits.bits(6, 4);
        bits.bits(2, 4);
        bits.bits(0, 3);
        bits.bits(0x2b7, 11);
        bits.bits(5, 5);
        bits.bits(1, 1);
        bits.bits(3, 4);
        bits.align();
        return config;
    }

    auto adts_of(const std::filesystem::path& path) -> coded {
        const auto file = contents(path);
        auto read = coded{};
        for (auto at = 0uz; at + 7 <= file.size();) {
            auto bits = detail::fast_bit_reader{std::span{file}.subspan(at, 7)};
            bits.skip(15);
            const auto header = bits.flag() ? 7uz : 9uz;
            const auto object = bits.bits(2) + 1;
            const auto rate = bits.bits(4);
            bits.skip(1);
            const auto channels = bits.bits(3);
            bits.skip(4);
            const auto length = bits.bits(13);
            EXPECT_GE(length, header);
            EXPECT_LE(at + length, file.size());
            if (length < header || at + length > file.size()) {
                break;
            }

            read.stream.config = config_of(object, rate, channels);
            read.packets.emplace_back(file.begin() + static_cast<std::ptrdiff_t>(at + header),
                                      file.begin() + static_cast<std::ptrdiff_t>(at + length));
            at += length;
        }

        read.stream.codec = "aac";
        read.stream.sound = {
            .rate = detail::read_aac_config(read.stream.config).value().rate,
            .channels = detail::aac_layout(detail::read_aac_config(read.stream.config)->channels).value(),
        };
        return read;
    }

    auto reference_of(const std::filesystem::path& path) -> std::vector<float> {
        return tests::samples<std::int16_t>(contents(path)) |
               std::views::transform([](std::int16_t value) -> float { return value * step; }) |
               std::ranges::to<std::vector>();
    }

    auto furthest(std::span<const float> left, std::span<const float> right) -> float {
        auto largest = 0.0f;
        for (auto i = 0uz; i < std::min(left.size(), right.size()); i++) {
            largest = std::max(largest, std::abs(left[i] - right[i]));
        }

        return largest;
    }

    auto write_stereo_program(detail::bit_writer& bits) -> void {
        bits.bits(0, 4);
        bits.bits(1, 2);
        bits.bits(4, 4);
        bits.bits(1, 4);
        bits.zeros(4 + 4 + 2 + 3 + 4 + 3);
        bits.bits(1, 1);
        bits.bits(0, 4);
        bits.align();
        bits.bits(0, 8);
    }

    auto program_element() -> std::vector<std::byte> {
        auto element = std::vector<std::byte>{};
        auto bits = detail::bit_writer{element};
        bits.bits(5, 3);
        write_stereo_program(bits);
        return element;
    }

    auto config_with_program() -> std::vector<std::byte> {
        auto config = std::vector<std::byte>{};
        auto bits = detail::bit_writer{config};
        bits.bits(2, 5);
        bits.bits(4, 4);
        bits.bits(0, 4);
        bits.bits(0, 3);
        write_stereo_program(bits);
        return config;
    }

    TEST(media_aac, decodes_ffmpegs_stereo_stream_within_a_16_bit_step_of_ffmpegs_own_output) {
        const auto file = adts_of(tests::sound_fixture("aac_stereo.aac"));
        const auto expected = reference_of(tests::sound_fixture("aac_stereo.s16"));
        auto decoder = media::aac::decoder::make(file.stream);
        ASSERT_TRUE(decoder) << decoder.error();

        auto decoded = std::vector<float>{};
        auto samples = std::vector<float>{};
        for (const auto& packet : file.packets) {
            ASSERT_TRUE(decoder->decode(packet, samples));
            EXPECT_EQ(samples.size(), 2 * detail::packet_length(file.stream, packet).value_or(0));
            decoded.append_range(samples);
        }

        ASSERT_EQ(decoded.size(), expected.size());
        EXPECT_LT(furthest(decoded, expected), step);
    }

    TEST(media_aac, refuses_every_kind_of_aac_but_lc_by_name) {
        struct refusal {
            std::vector<std::byte> config;
            std::uint32_t rate;
            std::string_view named;
        };

        const auto refusals = std::vector<refusal>{
            {.config = config_of(1, 4, 2), .rate = 44'100, .named = "AAC Main"},
            {.config = config_of(3, 4, 2), .rate = 44'100, .named = "AAC SSR"},
            {.config = config_of(4, 4, 2), .rate = 44'100, .named = "AAC LTP"},
            {.config = config_of(5, 6, 2), .rate = 24'000, .named = "HE-AAC"},
            {.config = config_of(42, 3, 2), .rate = 48'000, .named = "xHE-AAC"},
            {.config = sbr_signalled(), .rate = 24'000, .named = "signals SBR"},
            {.config = config_of(2, 4, 8), .rate = 44'100, .named = "configuration 8 is reserved"},
            {.config = config_of(2, 4, 2), .rate = 48'000, .named = "rate"},
            {.config = config_of(2, 4, 1), .rate = 44'100, .named = "channel count of 1"},
        };
        for (const auto& refused : refusals) {
            const auto stream = media::audio_stream{
                .codec = "aac",
                .config = refused.config,
                .sound = {.rate = refused.rate, .channels = media::stereo},
            };
            EXPECT_TRUE(tests::has_error(media::aac::decoder::make(stream), media::error_code::not_supported,
                                         refused.named))
                << refused.named;
        }
    }

    TEST(media_aac, gives_an_error_for_a_damaged_packet_and_decodes_the_ones_after_it) {
        const auto file = adts_of(tests::sound_fixture("aac_stereo.aac"));
        const auto expected = reference_of(tests::sound_fixture("aac_stereo.s16"));
        const auto damages = std::vector<std::vector<std::byte>>{
            file.packets[6] | std::views::take(file.packets[6].size() / 2) | std::ranges::to<std::vector>(),
            std::vector<std::byte>(200, std::byte{0x00}),
            std::vector<std::byte>(200, std::byte{0xff}),
            {},
        };
        for (const auto& damage : damages) {
            auto decoder = media::aac::decoder::make(file.stream);
            ASSERT_TRUE(decoder) << decoder.error();

            auto samples = std::vector<float>{};
            for (auto i = 0uz; i < file.packets.size(); i++) {
                if (i == 6) {
                    EXPECT_FALSE(decoder->decode(damage, samples));
                    continue;
                }

                ASSERT_TRUE(decoder->decode(file.packets[i], samples));
                const auto heard = std::span{expected}.subspan(i * samples.size(), samples.size());
                if (i == 7) {
                    EXPECT_TRUE(std::ranges::all_of(
                        samples, [](float value) -> bool { return std::abs(value) < 4.0f; }));
                } else {
                    EXPECT_LT(furthest(samples, heard), step) << "packet " << i;
                }
            }
        }
    }

    TEST(media_aac, adds_every_pulse_of_one_line_to_the_largest_value_a_packet_can_code) {
        const auto stream = media::audio_stream{
            .codec = "aac",
            .config = config_of(2, 4, 1),
            .sound = {.rate = 44'100, .channels = media::mono},
        };
        auto decoder = media::aac::decoder::make(stream);
        ASSERT_TRUE(decoder) << decoder.error();

        auto packet = std::vector<std::byte>{};
        auto bits = detail::bit_writer{packet};
        bits.zeros(3 + 4);
        bits.bits(100, 8);
        bits.zeros(4);
        bits.bits(1, 6);
        bits.bits(0, 1);
        bits.bits(11, 4);
        bits.bits(1, 5);
        bits.bits(0, 1);

        bits.bits(0b111, 3);
        bits.zeros(6);
        for (auto i = 0; i < 4; i++) {
            bits.bits(15, 9);
        }

        bits.zeros(2);
        bits.bits(450, 9);
        bits.bits(0, 1);
        bits.bits(0x1fe, 9);
        bits.bits(0xfff, 12);
        bits.bits(0, 4);
        bits.bits(7, 3);
        bits.align();

        auto samples = std::vector<float>{};
        const auto decoded = decoder->decode(packet, samples);
        ASSERT_TRUE(decoded) << decoded.error();
        const auto amplitude = std::pow(8'251.0, 4.0 / 3.0) / (1'024.0 * 32'768.0);
        const auto windowed = (1.0 - std::sqrt(0.5)) / 2.0;
        EXPECT_NEAR(std::ranges::max(samples), amplitude * windowed, 1e-8);
    }

    TEST(media_aac, takes_its_channels_from_a_program_config_element_in_its_config_or_first_packet) {
        const auto file = adts_of(tests::sound_fixture("aac_stereo.aac"));
        const auto expected = reference_of(tests::sound_fixture("aac_stereo.s16"));
        auto configured = file.stream;
        configured.config = config_with_program();
        EXPECT_EQ(detail::aac_program_layout(configured.config), media::stereo);

        configured.sound.channels = {.count = 2, .speakers = 0x600};
        EXPECT_TRUE(tests::has_error(media::aac::decoder::make(configured), media::error_code::not_supported,
                                     "speakers 0x3"));

        configured.sound.channels = media::stereo;
        auto from_config = media::aac::decoder::make(configured);
        ASSERT_TRUE(from_config) << from_config.error();

        auto stream = file.stream;
        stream.config = config_of(2, 4, 0);
        EXPECT_FALSE(detail::aac_program_layout(stream.config));
        auto decoder = media::aac::decoder::make(stream);
        ASSERT_TRUE(decoder) << decoder.error();

        auto samples = std::vector<float>{};
        EXPECT_TRUE(tests::has_error(decoder->decode(file.packets[0], samples),
                                     media::error_code::invalid_data, "channel configuration"));

        auto first = program_element();
        first.append_range(file.packets[0]);
        auto decoded = std::vector<float>{};
        auto configured_decoded = std::vector<float>{};
        for (auto i = 0uz; i < file.packets.size(); i++) {
            ASSERT_TRUE(decoder->decode(i == 0 ? first : file.packets[i], samples));
            decoded.append_range(samples);
            ASSERT_TRUE(from_config->decode(file.packets[i], samples));
            configured_decoded.append_range(samples);
        }

        EXPECT_LT(furthest(decoded, expected), step);
        EXPECT_EQ(decoded, configured_decoded);
    }

    TEST(media_aac, decodes_after_a_reset_as_a_new_decoder_would) {
        const auto file = adts_of(tests::sound_fixture("aac_stereo.aac"));
        auto used = media::aac::decoder::make(file.stream);
        auto fresh = media::aac::decoder::make(file.stream);
        ASSERT_TRUE(used && fresh);

        auto samples = std::vector<float>{};
        for (auto i = 0uz; i < 10; i++) {
            ASSERT_TRUE(used->decode(file.packets[i], samples));
        }

        used->reset();
        auto expected = std::vector<float>{};
        ASSERT_TRUE(used->decode(file.packets[10], samples));
        ASSERT_TRUE(fresh->decode(file.packets[10], expected));
        EXPECT_EQ(samples, expected);
    }
} // namespace
