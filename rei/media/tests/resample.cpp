#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <span>
#include <vector>

#include "gtest/gtest.h"

#include "rei/media/audio/resample.hpp"
#include "rei/media/detail/targets.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tests/support.hpp"
#include "rei/media/tracks.hpp"

#include "hwy/targets.h"

namespace rei::media::tests {
    namespace {
        auto converted(const media::sound_info& from, const media::sound_info& into,
                       std::span<const float> input, std::size_t block) -> std::vector<float> {
            auto converter = media::resampler::make(from, into);
            EXPECT_TRUE(converter) << converter.error();
            auto output = std::vector<float>{};
            auto piece = std::vector<float>{};
            const auto step = block * from.channels.count;
            for (auto start = 0uz; start < input.size(); start += step) {
                EXPECT_TRUE(
                    converter->convert(input.subspan(start, std::min(step, input.size() - start)), piece));
                output.append_range(piece);
            }

            converter->flush(piece);
            output.append_range(piece);
            return output;
        }

        auto sine(std::uint32_t rate, double frequency, std::size_t length) -> std::vector<float> {
            auto values = std::vector<float>(length);
            for (auto i = 0uz; i < length; i++) {
                values[i] = static_cast<float>(
                    std::sin(2 * std::numbers::pi * frequency * static_cast<double>(i) / rate));
            }

            return values;
        }

        auto mono(std::uint32_t rate) -> media::sound_info {
            return {.rate = rate, .channels = media::mono};
        }

        class media_resampler : public testing::Test {
          protected:
            auto TearDown() -> void override { hwy::SetSupportedTargetsForTest(0); }
        };

        TEST_F(media_resampler,
               gives_the_same_samples_in_any_blocks_starting_at_zero_with_the_length_the_ratio_gives) {
            const auto input = sine(44'100, 997, 4'001);
            for (const auto unit : hwy::SupportedAndGeneratedTargets()) {
                hwy::SetSupportedTargetsForTest(unit);
                SCOPED_TRACE(hwy::TargetName(unit));
                const auto whole = converted(mono(44'100), mono(48'000), input, input.size());
                EXPECT_EQ(whole.size(), 4'355uz);
                for (const auto block : {1uz, 7uz, 1'000uz}) {
                    EXPECT_EQ(converted(mono(44'100), mono(48'000), input, block), whole) << block;
                }

                const auto expected = sine(48'000, 997, whole.size());
                auto worst = 0.0f;
                for (auto i = 500uz; i < whole.size() - 500; i++) {
                    worst = std::max(worst, std::abs(whole[i] - expected[i]));
                }
                EXPECT_LT(worst, 1e-5f);
            }

            EXPECT_EQ(converted(mono(48'000), mono(44'100), std::vector<float>(1'001), 64).size(), 920uz);
            EXPECT_EQ(converted(mono(8'000), mono(384'000), std::vector<float>(3), 1).size(), 144uz);
            EXPECT_EQ(converted(mono(44'100), mono(44'100), input, 333), input);
        }

        TEST_F(media_resampler, keeps_a_tone_below_the_new_nyquist_and_removes_one_above_it) {
            const auto measure = [](std::uint32_t from, std::uint32_t into, double frequency) -> double {
                const auto output = converted(mono(from), mono(into), sine(from, frequency, from / 4), 4'096);
                const auto expected = frequency < into / 2.0 ? sine(into, frequency, output.size())
                                                             : std::vector<float>(output.size());
                auto power = 0.0;
                const auto margin = output.size() / 4;
                for (auto i = margin; i < output.size() - margin; i++) {
                    power += std::pow(static_cast<double>(output[i] - expected[i]), 2);
                }

                return 10 * std::log10(2 * power / static_cast<double>(output.size() - (2 * margin)));
            };

            for (const auto unit : hwy::SupportedAndGeneratedTargets()) {
                hwy::SetSupportedTargetsForTest(unit);
                SCOPED_TRACE(hwy::TargetName(unit));
                EXPECT_LT(measure(48'000, 44'100, 1'000), -110);
                EXPECT_LT(measure(48'000, 44'100, 19'900), -110);
                EXPECT_LT(measure(48'000, 44'100, 22'500), -110);
                EXPECT_LT(measure(96'000, 22'050, 40'000), -110);
                EXPECT_LT(measure(22'050, 96'000, 10'000), -110);
            }
        }

        TEST_F(media_resampler, mixes_by_speaker_drops_low_frequency_and_refuses_what_it_cant_convert) {
            const auto mixed = [](const media::channel_layout& from, const media::channel_layout& into,
                                  std::span<const float> sample) -> std::vector<float> {
                return converted({.rate = 48'000, .channels = from}, {.rate = 48'000, .channels = into},
                                 sample, 1);
            };
            const auto half = std::numbers::sqrt2_v<float> / 2;

            const auto surround = std::vector<float>{1, 2, 4, 8, 16, 32};
            const auto stereo = mixed(media::surround_5_1, media::stereo, surround);
            ASSERT_EQ(stereo.size(), 2uz);
            EXPECT_FLOAT_EQ(stereo[0], 1 + (4 * half) + (16 * half));
            EXPECT_FLOAT_EQ(stereo[1], 2 + (4 * half) + (32 * half));

            EXPECT_EQ(mixed(media::stereo, media::mono, std::vector<float>{0.5f, -1}),
                      std::vector<float>{-0.25f});
            EXPECT_EQ(mixed(media::mono, media::stereo, std::vector<float>{0.75f}),
                      (std::vector<float>{0.75f, 0.75f}));
            EXPECT_EQ(mixed(media::stereo, media::stereo, std::vector<float>{3, -3}),
                      (std::vector<float>{3, -3}));

            const auto sides = media::channel_layout{.count = 6, .speakers = 0x60f};
            EXPECT_EQ(mixed(sides, media::surround_5_1, surround), (std::vector<float>{1, 2, 4, 8, 16, 32}));

            const auto unnamed = media::channel_layout{.count = 3, .speakers = 0};
            EXPECT_TRUE(has_error(media::resampler::make({.rate = 48'000, .channels = unnamed}, {}),
                                  media::error_code::not_supported, "without speakers"));
            EXPECT_TRUE(has_error(media::resampler::make(mono(4'000), mono(48'000)),
                                  media::error_code::not_supported, "8000"));
            EXPECT_TRUE(
                has_error(media::resampler::make(mono(48'000),
                                                 {.rate = 48'000, .channels = {.count = 2, .speakers = 0x1}}),
                          media::error_code::invalid_argument, "isn't a sound"));
        }
    } // namespace
} // namespace rei::media::tests
