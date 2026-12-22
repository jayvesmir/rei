#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <format>
#include <mutex>
#include <optional>
#include <print>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#define NOMINMAX 1
#define WIN32_LEAN_AND_MEAN 1
#include <windows.h>

#include <mmeapi.h>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tests/heard.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        using namespace std::chrono_literals;

        constexpr auto info = media::sound_info{};
        constexpr auto sample_time = media::time_base{.numerator = 1, .denominator = info.rate};
        constexpr auto channels = std::size_t{info.channels.count};
        constexpr auto block_samples = 480uz;
        constexpr auto block = block_samples * channels;
        constexpr auto shortest_silence = block / 10;
        constexpr auto longest_break = 8 * block;
        constexpr auto clock_error = 2uz;
        constexpr auto piece_samples = 48uz;
        constexpr auto most_pieces_told = 120uz;

        struct reading {
            media::ticks sample;
            detail::speaker_time due;
        };

        struct joined_sound {
            std::vector<float> values;
            std::size_t silences{};
        };

        struct followed_blocks {
            std::vector<float> heard;
            std::vector<float> played;
            std::size_t samples_after{};
            std::string breaks;
        };

        class played_sound {
          private:
            mutable std::mutex m_mutex;
            std::vector<float> m_values;
            std::size_t m_next{};
            std::vector<tests::reading> m_readings;
            std::vector<tests::reading> m_asked;
            std::string m_changes;

            auto _fill(std::span<float> into) -> void {
                const auto lock = std::scoped_lock{m_mutex};
                const auto rest = std::span{m_values}.subspan(m_next);
                const auto given = rest.first(std::min(rest.size(), into.size()));
                std::ranges::fill(std::ranges::copy(given, into.begin()).out, into.end(), 0.0F);
                m_next += given.size();
                m_asked.push_back({
                    .sample = (m_asked.empty() ? 0 : m_asked.back().sample) +
                              static_cast<media::ticks>(into.size() / channels),
                    .due = std::chrono::steady_clock::now(),
                });
            }

          public:
            explicit played_sound(std::size_t blocks) : m_values(blocks * block) {
                auto noise = std::mt19937{};
                std::ranges::generate(m_values, [&noise] -> float {
                    const auto drawn = noise();
                    const auto level = tests::signal(drawn >> 1U);
                    return (drawn & 1U) != 0 ? level : -level;
                });
            }

            [[nodiscard]] auto feed() -> detail::speaker_feed {
                return {
                    .fill = [this](std::span<float> into) -> void { _fill(into); },
                    .heard = [this](media::ticks sample, detail::speaker_time due) -> void {
                        const auto lock = std::scoped_lock{m_mutex};
                        m_readings.push_back({.sample = sample, .due = due});
                    },
                    .changed = [this](const std::optional<rei::error>& lost) -> void {
                        const auto lock = std::scoped_lock{m_mutex};
                        m_changes += lost ? lost->detail() + "; " : "another default output; ";
                    },
                };
            }

            auto go_on_from(std::size_t position) -> void {
                const auto lock = std::scoped_lock{m_mutex};
                m_next = position * block;
                m_readings.clear();
            }

            [[nodiscard]] auto blocks() const -> std::size_t { return m_values.size() / block; }

            [[nodiscard]] auto block_at(std::size_t position) const -> std::span<const float> {
                return std::span{m_values}.subspan(position * block, block);
            }

            [[nodiscard]] auto readings() const -> std::vector<tests::reading> {
                const auto lock = std::scoped_lock{m_mutex};
                return m_readings;
            }

            [[nodiscard]] auto asked() const -> std::vector<tests::reading> {
                const auto lock = std::scoped_lock{m_mutex};
                return m_asked;
            }

            [[nodiscard]] auto values() const -> std::span<const float> { return m_values; }

            [[nodiscard]] auto heard_blocks() const -> std::size_t {
                const auto lock = std::scoped_lock{m_mutex};
                return m_readings.empty()
                           ? 0
                           : static_cast<std::size_t>(m_readings.back().sample) / block_samples;
            }

            [[nodiscard]] auto samples_given() const -> std::size_t {
                const auto lock = std::scoped_lock{m_mutex};
                return m_next / channels;
            }

            [[nodiscard]] auto changes() const -> std::string {
                const auto lock = std::scoped_lock{m_mutex};
                return m_changes;
            }
        };

        template <typename Condition> auto eventually(Condition met) -> bool {
            const auto until = std::chrono::steady_clock::now() + 10s;
            while (!met()) {
                if (std::chrono::steady_clock::now() > until) {
                    return false;
                }
                std::this_thread::sleep_for(5ms);
            }

            return true;
        }

        auto starts(detail::system_output& output) -> testing::AssertionResult {
            if (const auto started = output.start(); !started) {
                return testing::AssertionFailure() << started.error().detail();
            }

            return testing::AssertionSuccess();
        }

        auto hears(const played_sound& played, std::size_t blocks) -> testing::AssertionResult {
            const auto waited = eventually(
                [&] -> bool { return played.heard_blocks() >= blocks || !played.changes().empty(); });
            if (!waited || !played.changes().empty()) {
                return testing::AssertionFailure()
                       << played.heard_blocks() << " of " << blocks << " blocks heard; " << played.changes();
            }

            return testing::AssertionSuccess();
        }

        auto is_sound(float value) -> bool {
            return value != 0;
        }

        auto first_sound(const tests::recording& recording) -> std::size_t {
            return static_cast<std::size_t>(std::ranges::find_if(recording.samples, is_sound) -
                                            recording.samples.begin()) /
                   channels;
        }

        auto ends_in_silence(const tests::recording& recording) -> bool {
            const auto heard = std::span{recording.samples};
            return std::ranges::any_of(heard, is_sound) &&
                   std::ranges::none_of(heard.last(std::min(block, heard.size())), is_sound);
        }

        auto described(const tests::recording& recording) -> std::string {
            return std::format("{} of the {} captured values are not silent",
                               std::ranges::count_if(recording.samples, is_sound), recording.samples.size());
        }

        auto without_silences(std::span<const float> heard) -> tests::joined_sound {
            auto joined = tests::joined_sound{};
            auto silent = 0uz;
            for (const auto value : heard) {
                if (!is_sound(value)) {
                    silent++;
                    continue;
                }
                if (!joined.values.empty() && silent >= shortest_silence) {
                    joined.silences++;
                } else if (!joined.values.empty()) {
                    joined.values.resize(joined.values.size() + silent);
                }
                joined.values.push_back(value);
                silent = 0;
            }

            return joined;
        }

        auto is_block(std::span<const float> heard, std::span<const float> played) -> bool {
            auto product = 0.0;
            auto heard_power = 0.0;
            auto played_power = 0.0;
            for (auto i = 0uz; i < block; i++) {
                product += double{heard[i]} * played[i];
                heard_power += double{heard[i]} * heard[i];
                played_power += double{played[i]} * played[i];
            }

            return product > 0.5 * std::sqrt(heard_power * played_power);
        }

        auto find_block(std::span<const float> heard, std::span<const float> played)
            -> std::optional<std::size_t> {
            for (auto i = 0uz; i + block <= heard.size() && i <= longest_break; i += channels) {
                if (is_block(heard.subspan(i, block), played)) {
                    return i;
                }
            }

            return std::nullopt;
        }

        auto follow(std::span<const float> heard, const played_sound& played, std::size_t before_the_flush,
                    std::size_t after_the_flush) -> tests::followed_blocks {
            auto followed = tests::followed_blocks{};
            auto missing = 0uz;
            const auto expect = [&](std::size_t number) -> void {
                const auto wanted = played.block_at(number);
                const auto found = find_block(heard, wanted);
                if (!found) {
                    missing++;
                    return;
                }
                if (missing > 0) {
                    followed.breaks += std::format("{} blocks missing before block {}; ", missing, number);
                }
                if (*found != 0 && number != after_the_flush) {
                    followed.breaks +=
                        std::format("{} samples too many before block {}; ", *found / channels, number);
                }

                const auto got = heard.subspan(*found, block);
                followed.heard.insert(followed.heard.end(), got.begin(), got.end());
                followed.played.insert(followed.played.end(), wanted.begin(), wanted.end());
                heard = heard.subspan(*found + block);
                missing = 0;
            };

            for (auto i = 0uz; i < before_the_flush; i++) {
                expect(i);
            }
            for (auto i = after_the_flush; i < played.blocks(); i++) {
                expect(i);
            }
            if (missing > 0) {
                followed.breaks += std::format("{} blocks missing at the end", missing);
            }

            followed.samples_after = heard.size() / channels;
            return followed;
        }

        auto gain_of(const tests::followed_blocks& followed) -> double {
            auto product = 0.0;
            auto power = 0.0;
            for (auto i = 0uz; i < followed.heard.size(); i++) {
                product += double{followed.heard[i]} * followed.played[i];
                power += double{followed.played[i]} * followed.played[i];
            }

            return product / power;
        }

        auto residual_of(const tests::followed_blocks& followed, double gain) -> double {
            auto left = 0.0;
            auto power = 0.0;
            for (auto i = 0uz; i < followed.heard.size(); i++) {
                const auto wanted = gain * followed.played[i];
                left += (followed.heard[i] - wanted) * (followed.heard[i] - wanted);
                power += wanted * wanted;
            }

            return 10 * std::log10(left / power);
        }

        auto level_of(std::span<const float> heard, std::span<const float> played) -> std::optional<double> {
            auto product = 0.0;
            auto heard_power = 0.0;
            auto played_power = 0.0;
            for (auto i = 0uz; i < heard.size(); i++) {
                product += double{heard[i]} * played[i];
                heard_power += double{heard[i]} * heard[i];
                played_power += double{played[i]} * played[i];
            }
            if (product <= 0.7 * std::sqrt(heard_power * played_power)) {
                return std::nullopt;
            }

            return product / played_power;
        }

        auto tell_pieces(const tests::recording& recording, std::span<const float> played) -> void {
            constexpr auto piece = piece_samples * channels;
            const auto heard = std::span{recording.samples};
            auto told = 0uz;
            auto expected = 0uz;
            auto silent = 0uz;
            for (auto from = 0uz; from + piece <= heard.size() && told < most_pieces_told;) {
                if (std::ranges::none_of(heard.subspan(from, channels), is_sound)) {
                    silent++;
                    from += channels;
                    continue;
                }

                const auto taken = heard.subspan(from, piece);
                auto place = std::optional<std::size_t>{};
                auto level = std::optional<double>{};
                if (expected + piece <= played.size()) {
                    level = level_of(taken, played.subspan(expected, piece));
                    place = expected;
                }
                for (auto i = 0uz; !level && i + piece <= played.size(); i += channels) {
                    level = level_of(taken, played.subspan(i, piece));
                    place = i;
                }

                if (silent > 0 || !level || place != expected || std::abs(*level - 1) > 0.02) {
                    std::println("piece: heard {} after {} silent, played {}, level {:.3f}", from / channels,
                                 silent, level ? static_cast<std::ptrdiff_t>(*place / channels) : -1,
                                 level.value_or(0));
                    told++;
                }
                expected = level ? *place + piece : expected + piece;
                silent = 0;
                from += piece;
            }
        }

        TEST(speaker_output, without_a_device_open_says_no_device) {
            if (waveOutGetNumDevs() > 0) {
                GTEST_SKIP() << "this machine has a sound output";
            }

            auto played = played_sound{0};
            const auto abandoned = std::atomic<bool>{};
            const auto output = detail::system_output::open(info, played.feed(), abandoned);
            ASSERT_FALSE(output);
            EXPECT_EQ(output.error().code(), media::error_code::no_device) << output.error().detail();
        }

        TEST(speaker_output, a_format_windows_refuses_fails_with_the_call_and_its_code) {
            REI_RECORD_OR_SKIP(capture, info);
            auto played = played_sound{0};
            const auto abandoned = std::atomic<bool>{};
            const auto output = detail::system_output::open({.rate = 0}, played.feed(), abandoned);
            ASSERT_FALSE(output);
            EXPECT_EQ(output.error().code(), media::error_code::device_failed);
            EXPECT_TRUE(output.error().detail().starts_with("IAudioClient::Initialize returned 0x8"))
                << output.error().detail();
        }

        TEST(speaker_output, every_block_is_heard_once_and_in_order_over_a_pause_and_a_flush) {
            REI_RECORD_OR_SKIP(capture, info);
            auto played = played_sound{300};
            const auto abandoned = std::atomic<bool>{};
            auto output = detail::system_output::open(info, played.feed(), abandoned);
            ASSERT_TRUE(output) << output.error().detail();

            ASSERT_TRUE(starts(*output));
            EXPECT_GE(played.samples_given(), block_samples);
            ASSERT_TRUE(hears(played, 50));
            EXPECT_EQ(output->stop(), 0);
            std::println("the pause: heard {}, handed over {}, the first time {}",
                         played.readings().back().sample, played.asked().back().sample,
                         played.asked().front().sample);
            std::this_thread::sleep_for(50ms);
            ASSERT_TRUE(starts(*output));
            ASSERT_TRUE(hears(played, 100));
            EXPECT_EQ(output->stop(), 0);
            std::println("the flush: heard {}, handed over {}", played.readings().back().sample,
                         played.asked().back().sample);
            const auto before_the_flush = played.heard_blocks() - clock_error;
            output->flush();
            played.go_on_from(200);
            ASSERT_TRUE(starts(*output));
            ASSERT_TRUE(hears(played, 100));
            ASSERT_TRUE(eventually([&] -> bool { return ends_in_silence(capture->heard()); }))
                << described(capture->heard());

            const auto recording = capture->heard();
            const auto heard = without_silences(recording.samples);
            const auto followed = follow(heard.values, played, before_the_flush, 200);
            const auto gain = gain_of(followed);
            std::println(
                "loopback: offset {} samples, gain {:.6f}, residual {:.1f} dB, {} of {} blocks in order",
                first_sound(recording), gain, residual_of(followed, gain), followed.heard.size() / block,
                before_the_flush + 100);
            std::println("loopback: {} silences inside, up to 2 are the pause and the flush", heard.silences);
            tell_pieces(recording, played.values());

            EXPECT_EQ(followed.breaks, "") << described(recording);
            EXPECT_LT(followed.samples_after, block_samples);
            EXPECT_EQ(played.changes(), "");
        }

        TEST(speaker_output, the_clock_follows_the_capture_and_starts_again_after_a_flush) {
            REI_RECORD_OR_SKIP(capture, info);
            auto played = played_sound{150};
            const auto abandoned = std::atomic<bool>{};
            auto output = detail::system_output::open(info, played.feed(), abandoned);
            ASSERT_TRUE(output) << output.error().detail();

            auto recordings = std::vector<tests::reading>{};
            ASSERT_TRUE(starts(*output));
            ASSERT_TRUE(eventually([&] -> bool {
                const auto recording = capture->heard();
                recordings.push_back({
                    .sample = static_cast<media::ticks>(recording.samples.size() / channels),
                    .due = recording.end,
                });
                return played.heard_blocks() >= 150 || !played.changes().empty();
            }));
            ASSERT_EQ(played.changes(), "");
            const auto readings = played.readings();
            const auto recording = capture->heard();
            ASSERT_TRUE(std::ranges::any_of(recording.samples, is_sound)) << described(recording);

            auto places = std::vector<media::ticks>{};
            for (auto i = 0uz; i < recording.samples.size() / channels; i++) {
                if (is_sound(recording.samples[i * channels])) {
                    places.push_back(static_cast<media::ticks>(i));
                }
            }

            auto behind = std::vector<double>{};
            for (const auto& [sample, due] : readings) {
                if (std::cmp_greater_equal(sample, places.size())) {
                    break;
                }

                const auto place = places[static_cast<std::size_t>(sample)];
                const auto captured = std::ranges::upper_bound(recordings, place, {}, &reading::sample);
                if (captured != recordings.end()) {
                    const auto then = captured->due - sample_time.to_duration(captured->sample - place);
                    behind.push_back(std::chrono::duration<double, std::milli>{due - then}.count());
                }
            }
            ASSERT_GE(behind.size(), 60uz);
            std::ranges::sort(behind);
            const auto middle = behind[behind.size() / 2];
            const auto spread =
                std::max(middle - behind[behind.size() / 20], behind[behind.size() * 19 / 20] - middle);
            std::println("clock: {} readings, {:.1f} ms behind the capture, nine of ten within {:.1f} ms",
                         behind.size(), middle, spread);

            auto taken_before = std::vector<double>{};
            const auto asked = played.asked();
            for (const auto& [sample, then] : asked | std::views::drop(1)) {
                const auto taken = sample - asked.front().sample;
                const auto after = std::ranges::lower_bound(readings, taken, {}, &reading::sample);
                if (after != readings.end()) {
                    const auto due = after->due - sample_time.to_duration(after->sample - taken);
                    taken_before.push_back(std::chrono::duration<double, std::milli>{due - then}.count());
                }
            }
            ASSERT_FALSE(taken_before.empty());
            std::ranges::sort(taken_before);
            std::println("clock: a sample is due {:.1f} ms after the engine took it, from {:.1f} to {:.1f}",
                         taken_before[taken_before.size() / 2], taken_before.front(), taken_before.back());
            EXPECT_LT(spread, 50);
            EXPECT_LT(std::abs(middle), 1'000);

            EXPECT_EQ(output->stop(), 0);
            output->flush();
            played.go_on_from(0);
            ASSERT_TRUE(starts(*output));
            ASSERT_TRUE(eventually([&] -> bool { return !played.readings().empty(); }));
            EXPECT_GT(played.readings().front().sample, 0);
            EXPECT_LT(played.readings().front().sample, 4'800);
        }
    } // namespace
} // namespace rei::media::tests
