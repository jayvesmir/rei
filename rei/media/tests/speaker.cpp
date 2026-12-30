#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <numeric>
#include <random>
#include <ranges>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/media/speaker.hpp"
#include "rei/media/tests/heard.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        using namespace std::chrono_literals;
        using media::speaker_state;

        constexpr auto clock_error = 10ms;

#if defined(_WIN32)
        // Process loopback gives a sample about 55 ms after Windows took it, whatever the device's own delay.
        constexpr auto recorder_is_exact = false;
        constexpr auto most_after_the_end = 70.0;
#else
        constexpr auto recorder_is_exact = true;
        constexpr auto most_after_the_end = 10.0;
#endif

        // macOS drops samples at a pause. Windows may play 10 ms twice, fading out the first time.
#if defined(__APPLE__)
        constexpr auto pause_drops_samples = true;
        constexpr auto pause_may_repeat_samples = false;
#elif defined(_WIN32)
        constexpr auto pause_drops_samples = false;
        constexpr auto pause_may_repeat_samples = true;
#else
        constexpr auto pause_drops_samples = false;
        constexpr auto pause_may_repeat_samples = false;
#endif

        constexpr auto block_length = media::ticks{480};
        constexpr auto block = static_cast<std::size_t>(block_length) * media::stereo.count;

        auto noise(std::size_t count, std::uint32_t levels = tests::signal_length) -> std::vector<float> {
            auto drawn = std::mt19937{};
            auto values = std::vector<float>(count);
            std::ranges::generate(values, [&] -> float {
                const auto number = drawn();
                const auto level = tests::signal((number >> 1U) % levels);
                return (number & 1U) != 0 ? level : -level;
            });

            return values;
        }

        class kept_source {
          private:
            media::sound_info m_info;
            std::span<const float> m_samples;
            std::size_t m_next{};

          public:
            kept_source(const media::sound_info& info, std::span<const float> samples)
                : m_info(info), m_samples(samples) {}

            [[nodiscard]] auto info() const noexcept -> const media::sound_info& { return m_info; }

            auto read(std::span<float> into) -> std::expected<std::size_t, rei::error> {
                const auto rest = m_samples.subspan(m_next);
                const auto given = rest.first(std::min(rest.size(), into.size()));
                std::ranges::copy(given, into.begin());
                m_next += given.size();
                return given.size();
            }

            auto seek(std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
                const auto sample = media::time_base{.denominator = m_info.rate}.to_ticks(time);
                m_next = std::min(static_cast<std::size_t>(sample) * m_info.channels.count, m_samples.size());
                return {};
            }
        };

        template <typename ConditionType> auto eventually(ConditionType condition) -> bool {
            const auto limit = std::chrono::steady_clock::now() + 20s;
            while (!condition()) {
                if (std::chrono::steady_clock::now() > limit) {
                    return false;
                }

                std::this_thread::sleep_for(1ms);
            }

            return true;
        }

        auto without_silence(const tests::recording& recording) -> std::vector<float> {
            return recording.samples |
                   std::views::filter([](float sample) -> bool { return sample != 0.0F; }) |
                   std::ranges::to<std::vector>();
        }

        auto heard_after(const tests::recording& recording, std::chrono::steady_clock::time_point ended_at)
            -> double {
            const auto silence = std::ranges::find_if(recording.samples | std::views::reverse,
                                                      [](float sample) -> bool { return sample != 0.0F; }) -
                                 recording.samples.rbegin();
            const auto end = recording.end - media::time_base{.denominator = recording.info.rate}.to_duration(
                                                 silence / recording.info.channels.count);
            return std::chrono::duration<double, std::milli>{end - ended_at}.count();
        }

        auto is_heard(std::span<const float> heard, std::span<const float> played) -> bool {
            if (recorder_is_exact) {
                return std::ranges::equal(heard, played);
            }

            const auto alike = std::inner_product(heard.begin(), heard.end(), played.begin(), 0.0);
            const auto power = std::inner_product(heard.begin(), heard.end(), heard.begin(), 0.0) *
                               std::inner_product(played.begin(), played.end(), played.begin(), 0.0);
            return alike > 0.5 * std::sqrt(power);
        }

        auto places_of(std::span<const float> played, std::span<const float> heard, std::size_t farthest)
            -> std::vector<std::size_t> {
            auto places = std::vector<std::size_t>{};
            auto next = 0uz;
            for (auto from = 0uz; from + block <= played.size(); from += block) {
                const auto wanted = played.subspan(from, block);
                for (auto i = next; i + block <= heard.size() && i <= next + farthest;
                     i += media::stereo.count) {
                    if (is_heard(heard.subspan(i, block), wanted)) {
                        places.push_back(i);
                        next = i + block;
                        break;
                    }
                }
            }

            return places;
        }

        TEST(speaker, plays_a_source_to_its_end) {
            REI_RECORD_OR_SKIP(recorder, media::sound_info{});
            const auto device = recorder->heard().info;
            ASSERT_EQ(device.channels.count, media::stereo.count) << "blocks of stereo are compared";

            constexpr auto blocks = 45uz;
            const auto played = noise(blocks * block);
            auto speaker = media::speaker::make(kept_source{{.rate = device.rate}, played});
            ASSERT_TRUE(speaker) << speaker.error();
            speaker->play();

            auto before = speaker->position();
            EXPECT_TRUE(eventually([&] -> bool {
                const auto position = speaker->position();
                EXPECT_GE(position, before);
                before = position;
                return speaker->state() == speaker_state::ended;
            }));
            const auto ended_at = std::chrono::steady_clock::now();
            EXPECT_FALSE(speaker->error());
            EXPECT_EQ(speaker->position(),
                      media::time_base{.denominator = device.rate}.to_duration(blocks * block_length));

            auto heard = std::vector<float>{};
            eventually([&] -> bool {
                heard = without_silence(recorder->heard());
                return heard.size() >= played.size();
            });
            const auto places = places_of(played, heard, 0);
            ASSERT_EQ(places.size(), blocks) << heard.size() << " of " << played.size() << " values heard";
            EXPECT_LT(heard.size(), played.size() + block);
            EXPECT_LE(heard_after(recorder->heard(), ended_at), most_after_the_end) << "milliseconds";
        }

        TEST(speaker, pause_seek_and_resume_keep_the_position) {
            REI_RECORD_OR_SKIP(recorder, media::sound_info{});
            const auto device = recorder->heard().info;
            ASSERT_EQ(device.channels.count, media::stereo.count) << "blocks of stereo are compared";

            constexpr auto blocks = media::ticks{90};
            constexpr auto target = media::ticks{60};
            const auto base = media::time_base{.denominator = device.rate};
            const auto time_of = [&](media::ticks number) -> std::chrono::nanoseconds {
                return base.to_duration(number * block_length);
            };
            const auto played = noise(static_cast<std::size_t>(blocks) * block);
            auto speaker = media::speaker::make(kept_source{{.rate = device.rate}, played});
            ASSERT_TRUE(speaker) << speaker.error();

            speaker->play();
            ASSERT_TRUE(eventually([&] -> bool { return speaker->position() >= time_of(20); }));
            speaker->pause();
            const auto paused_at = speaker->position();
            EXPECT_EQ(speaker->state(), speaker_state::paused);
            std::this_thread::sleep_for(50ms);
            EXPECT_EQ(speaker->position(), paused_at);

            speaker->play();
            const auto resumed_at = speaker->position();
            EXPECT_GE(resumed_at, paused_at);
            ASSERT_TRUE(eventually([&] -> bool { return speaker->position() >= time_of(40); }));
            speaker->pause();
            const auto left_at = speaker->position();
            speaker->seek(time_of(target));
            EXPECT_EQ(speaker->position(), time_of(target));
            EXPECT_EQ(speaker->state(), speaker_state::paused);

            speaker->play();
            ASSERT_TRUE(eventually([&] -> bool { return speaker->state() == speaker_state::ended; }));
            const auto ended_at = std::chrono::steady_clock::now();
            EXPECT_EQ(speaker->position(), time_of(blocks));

            const auto surely_heard = base.to_ticks(left_at - (2 * clock_error)) / block_length;
            auto expected =
                std::vector(played.begin(), played.begin() + (surely_heard * std::ssize(played) / blocks));
            expected.append_range(std::span{played}.subspan(static_cast<std::size_t>(target) * block));

            auto heard = std::vector<float>{};
            auto places = std::vector<std::size_t>{};
            ASSERT_TRUE(eventually([&] -> bool {
                heard = without_silence(recorder->heard());
                places = places_of(expected, heard, device.rate);
                return places.size() == expected.size() / block;
            })) << places.size()
                << " of " << expected.size() / block << " blocks heard";
            auto breaks = 0;
            for (auto i = 1uz; i < places.size(); i++) {
                breaks += places[i] == places[i - 1] + block ? 0 : 1;
            }
            EXPECT_GE(breaks, pause_drops_samples ? 2 : 1);
            EXPECT_LE(breaks, pause_drops_samples || pause_may_repeat_samples ? 2 : 1);
            EXPECT_LE(heard_after(recorder->heard(), ended_at), most_after_the_end) << "milliseconds";

            if (pause_drops_samples) {
                const auto again = std::ranges::mismatch(heard, played).in1 - heard.begin();
                const auto goes_on = std::ranges::search(
                    played, std::span{heard}.subspan(static_cast<std::size_t>(again), block));
                const auto sample = (goes_on.begin() - played.begin()) / media::stereo.count;
                EXPECT_LE(resumed_at, base.to_duration(sample));
            }
        }

        TEST(speaker, a_source_of_another_rate_and_layout_lasts_as_long) {
            REI_RECORD_OR_SKIP(recorder, media::sound_info{});
            const auto device = recorder->heard().info;
            const auto info = media::sound_info{
                .rate = device.rate == 32'000 ? 44'100U : 32'000U,
                .channels = media::surround_5_1,
            };
            const auto length = media::ticks{info.rate * 3 / 10};
            const auto played = noise(static_cast<std::size_t>(length) * info.channels.count, 1U << 20U);
            auto speaker = media::speaker::make(kept_source{info, played});
            ASSERT_TRUE(speaker) << speaker.error();

            speaker->play();
            ASSERT_TRUE(eventually([&] -> bool { return speaker->state() == speaker_state::ended; }));
            EXPECT_EQ(speaker->position(), 300ms);

            const auto heard_for = [&] -> std::chrono::nanoseconds {
                const auto count = without_silence(recorder->heard()).size() / device.channels.count;
                return media::time_base{.denominator = device.rate}.to_duration(
                    static_cast<media::ticks>(count));
            };
            EXPECT_TRUE(eventually([&] -> bool { return heard_for() >= 290ms; }))
                << heard_for() / 1ms << " of 300 ms heard";
            EXPECT_LE(heard_for(), 310ms);
        }
    } // namespace
} // namespace rei::media::tests
