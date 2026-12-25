#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <iterator>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <gtest/gtest.h>

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/media/backend/pulse/api.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tests/heard.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    using namespace std::chrono_literals;

    namespace {
        constexpr auto after_the_flush = std::int64_t{8'000'000};
        constexpr auto wrong_value = std::int64_t{-1};

        struct told {
            std::int64_t value;
            detail::speaker_time due;
        };

        class source {
          private:
            std::int64_t m_channels;
            mutable std::mutex m_mutex;
            std::int64_t m_first{};
            std::int64_t m_next{};
            std::int64_t m_longest{};
            std::vector<tests::told> m_told;
            std::vector<rei::error> m_lost;

          public:
            explicit source(const media::sound_info& info) : m_channels(info.channels.count) {}

            [[nodiscard]] auto feed() -> detail::speaker_feed {
                return {
                    .fill = [this](std::span<float> into) -> void {
                        const auto lock = std::scoped_lock{m_mutex};
                        std::ranges::generate(into, [&] -> float { return tests::signal(m_next++); });
                        m_longest = std::max(m_longest, std::ssize(into));
                    },
                    .heard = [this](media::ticks sample, detail::speaker_time due) -> void {
                        const auto lock = std::scoped_lock{m_mutex};
                        m_told.push_back({.value = m_first + (sample * m_channels), .due = due});
                    },
                    .changed = [this](std::optional<rei::error> lost) -> void {
                        const auto lock = std::scoped_lock{m_mutex};
                        m_lost.push_back(lost.value());
                    },
                };
            }

            auto jump(std::int64_t value) -> void {
                const auto lock = std::scoped_lock{m_mutex};
                m_first = value;
                m_next = value;
            }

            [[nodiscard]] auto next() const -> std::int64_t {
                const auto lock = std::scoped_lock{m_mutex};
                return m_next;
            }

            [[nodiscard]] auto longest() const -> std::int64_t {
                const auto lock = std::scoped_lock{m_mutex};
                return m_longest;
            }

            [[nodiscard]] auto last_told() const -> std::int64_t {
                const auto lock = std::scoped_lock{m_mutex};
                return m_told.empty() ? 0 : m_told.back().value;
            }

            [[nodiscard]] auto take() -> std::vector<tests::told> {
                const auto lock = std::scoped_lock{m_mutex};
                return std::exchange(m_told, {});
            }

            [[nodiscard]] auto lost() const -> std::vector<rei::error> {
                const auto lock = std::scoped_lock{m_mutex};
                return m_lost;
            }
        };

        struct run {
            std::int64_t value;
            std::int64_t length;
            std::int64_t place;
        };

        auto runs_of(const tests::recording& recording) -> std::vector<run> {
            auto runs = std::vector<run>{};
            for (auto i = 0uz; i < recording.samples.size(); i++) {
                const auto sample = recording.samples[i];
                if (sample == 0.0F) {
                    continue;
                }

                const auto place = static_cast<std::int64_t>(i);
                const auto value =
                    std::llround(std::ldexp(static_cast<double>(sample), -tests::signal_exponent)) - 1;
                const auto exact = tests::signal(value) == sample;
                if (exact && !runs.empty() && runs.back().value + runs.back().length == value &&
                    runs.back().place + runs.back().length == place) {
                    runs.back().length++;
                } else {
                    runs.push_back({.value = exact ? value : wrong_value, .length = 1, .place = place});
                }
            }

            return runs;
        }

        template <typename ConditionType> auto eventually(ConditionType condition) -> bool {
            const auto limit = std::chrono::steady_clock::now() + 10s;
            while (!condition()) {
                if (std::chrono::steady_clock::now() >= limit) {
                    return false;
                }

                std::this_thread::sleep_for(5ms);
            }

            return true;
        }

        auto reaches(const tests::recorder& recorder, std::int64_t value) -> bool {
            return eventually([&] -> bool {
                const auto runs = runs_of(recorder.heard());
                const auto wrong = std::ranges::contains(runs, wrong_value, &run::value);
                return wrong || (!runs.empty() && runs.back().value + runs.back().length >= value);
            });
        }

        auto falls_silent(const tests::recorder& recorder) -> bool {
            return eventually([&] -> bool {
                const auto heard = recorder.heard();
                const auto silence = heard.samples | std::views::reverse |
                                     std::views::take_while([](float sample) -> bool { return sample == 0; });
                return std::ranges::distance(silence) >= heard.info.rate / 10 * heard.info.channels.count;
            });
        }
    } // namespace

    TEST(speaker_output, plays_every_sample_once_through_a_pause_and_a_flush) {
        for (const auto& info : {
                 media::sound_info{.channels = {.count = 2, .speakers = 0}},
                 media::sound_info{.rate = 44'100, .channels = media::surround_5_1},
                 media::sound_info{.rate = 16'000, .channels = media::mono},
             }) {
            SCOPED_TRACE(std::format("{} channels at {} Hz", info.channels.count, info.rate));
            REI_RECORD_OR_SKIP(recorder, info);

            const auto tenth = std::int64_t{info.rate / 10} * info.channels.count;
            const auto abandoned = std::atomic<bool>{false};
            auto source = tests::source{info};
            auto output = detail::system_output::open(info, source.feed(), abandoned);
            ASSERT_TRUE(output) << output.error();
            EXPECT_EQ(output->channels(), info.channels);

            ASSERT_TRUE(output->start());
            EXPECT_GT(source.next(), 0);
            ASSERT_TRUE(reaches(*recorder, tenth));
            EXPECT_EQ(output->stop(), 0);
            const auto kept = source.next();
            ASSERT_TRUE(falls_silent(*recorder));
            EXPECT_EQ(source.next(), kept);

            ASSERT_TRUE(output->start());
            ASSERT_TRUE(reaches(*recorder, kept + tenth));
            EXPECT_EQ(output->stop(), 0);
            const auto dropped = source.next();
            output->flush();
            ASSERT_TRUE(falls_silent(*recorder));
            EXPECT_EQ(source.next(), dropped);
            source.jump(after_the_flush);
            ASSERT_TRUE(output->start());
            ASSERT_TRUE(reaches(*recorder, after_the_flush + tenth));
            EXPECT_EQ(output->stop(), 0);

            const auto runs = runs_of(recorder->heard());
            ASSERT_EQ(runs.size(), 3uz);
            EXPECT_EQ(runs[0].value, 0);
            EXPECT_LT(runs[0].length, kept);
            EXPECT_EQ(runs[1].value, runs[0].length);
            EXPECT_LT(runs[1].value + runs[1].length, dropped);
            EXPECT_EQ(runs[2].value, after_the_flush);
            EXPECT_LE(source.longest(), tenth);
            EXPECT_TRUE(source.lost().empty());
        }
    }

    TEST(speaker_output, says_when_each_sample_is_heard) {
        const auto info = media::sound_info{};
        REI_RECORD_OR_SKIP(recorder, info);

        const auto tenth = std::int64_t{info.rate / 10} * info.channels.count;
        const auto abandoned = std::atomic<bool>{false};
        auto source = tests::source{info};
        auto output = detail::system_output::open(info, source.feed(), abandoned);
        ASSERT_TRUE(output) << output.error();

        auto stretches = std::vector<std::vector<tests::told>>{};
        const auto stop_with_an_answer_under_way = [&] -> void {
            EXPECT_TRUE(output->start());
            EXPECT_EQ(output->stop(), 0);
            stretches.push_back(source.take());
        };
        ASSERT_TRUE(output->start());
        ASSERT_TRUE(reaches(*recorder, 3 * tenth));
        stop_with_an_answer_under_way();
        ASSERT_TRUE(falls_silent(*recorder));
        ASSERT_TRUE(output->start());
        ASSERT_TRUE(reaches(*recorder, 6 * tenth));
        stop_with_an_answer_under_way();
        output->flush();
        source.jump(after_the_flush);
        ASSERT_TRUE(output->start());
        ASSERT_TRUE(reaches(*recorder, after_the_flush + (3 * tenth)));
        stop_with_an_answer_under_way();

        const auto recording = recorder->heard();
        const auto runs = runs_of(recording);
        ASSERT_EQ(runs.size(), stretches.size());
        for (const auto& [run, stretch] : std::views::zip(runs, stretches)) {
            auto off = std::vector<double>{};
            for (const auto& [value, due] : stretch) {
                EXPECT_GT(value, run.value);
                EXPECT_LE(value, run.value + run.length);
                const auto left = std::ssize(recording.samples) - (run.place + value - run.value);
                const auto heard = recording.end - media::time_base{.denominator = info.rate}.to_duration(
                                                       left / info.channels.count);
                off.push_back(std::abs(std::chrono::duration<double>(due - heard) / 1ms));
            }
            ASSERT_GE(off.size(), 3uz);
            std::ranges::sort(off);
            EXPECT_LT(off.at(off.size() / 2), 2.0);
        }
    }

    TEST(speaker_output, without_a_device_open_says_no_device) {
        auto abandoned = std::atomic<bool>{false};
        const auto refused = [&](const media::sound_info& info) -> rei::error {
            auto source = tests::source{info};
            const auto output = detail::system_output::open(info, source.feed(), abandoned);
            return output ? rei::error{std::error_code{}, "opened"} : output.error();
        };

        auto folder = std::string{"/tmp/rei-XXXXXX"};
        ASSERT_NE(::mkdtemp(folder.data()), nullptr);
        const auto path = folder + "/native";
        ::setenv("HOME", folder.c_str(), 1);
        ::setenv("PULSE_SERVER", ("unix:" + path).c_str(), 1);
        const auto nobody = refused({});
        EXPECT_EQ(nobody.code(), media::error_code::no_device);
        if (!pulse::load()) {
            EXPECT_TRUE(nobody.detail().contains("libpulse")) << nobody;
            std::filesystem::remove_all(folder);
            return;
        }
        EXPECT_TRUE(nobody.detail().contains("no PulseAudio server")) << nobody;
        EXPECT_EQ(refused({.channels = {.count = 257, .speakers = 0}}).code(),
                  media::error_code::device_failed);

        auto address = sockaddr_un{.sun_family = AF_UNIX, .sun_path = {}};
        path.copy(address.sun_path, sizeof(address.sun_path) - 1);
        const auto mute = ::socket(AF_UNIX, SOCK_STREAM, 0);
        ASSERT_EQ(::bind(mute, reinterpret_cast<const sockaddr*>(&address), sizeof(address)), 0);
        ASSERT_EQ(::listen(mute, 1), 0);

        const auto asked = std::chrono::steady_clock::now();
        const auto unanswered = refused({});
        EXPECT_LT(std::chrono::steady_clock::now() - asked, 4s);
        EXPECT_EQ(unanswered.code(), media::error_code::no_device);
        EXPECT_TRUE(unanswered.detail().contains("didn't answer")) << unanswered;
        ::close(::accept(mute, nullptr, nullptr));

        auto caller = std::int32_t{};
        auto left = std::jthread{[&] -> void {
            caller = ::accept(mute, nullptr, nullptr);
            abandoned = true;
        }};
        const auto asked_again = std::chrono::steady_clock::now();
        refused({});
        EXPECT_LT(std::chrono::steady_clock::now() - asked_again, 1s);

        left.join();
        ::close(caller);
        ::close(mute);
        std::filesystem::remove_all(folder);
    }

    TEST(speaker_output, goes_on_when_the_default_sink_changes) {
        const auto info = media::sound_info{};
        REI_RECORD_OR_SKIP(recorder, info);
        ::unsetenv("PULSE_LATENCY_MSEC");

        const auto tenth = std::int64_t{info.rate / 10} * info.channels.count;
        const auto abandoned = std::atomic<bool>{false};
        auto source = tests::source{info};
        auto output = detail::system_output::open(info, source.feed(), abandoned);
        ASSERT_TRUE(output) << output.error();
        ASSERT_TRUE(output->start());
        ASSERT_TRUE(reaches(*recorder, tenth));

        ASSERT_EQ(std::system("pactl load-module module-null-sink sink_name=other > /dev/null"), 0);
        ASSERT_EQ(std::system("pactl set-default-sink other"), 0);
        ASSERT_TRUE(falls_silent(*recorder));
        const auto moved = source.next();
        ASSERT_TRUE(eventually([&] -> bool { return source.last_told() > moved + tenth; }));

        ASSERT_EQ(std::system("pactl set-default-sink heard"), 0);
        ASSERT_TRUE(reaches(*recorder, source.next()));
        EXPECT_EQ(output->stop(), 0);
        ASSERT_TRUE(falls_silent(*recorder));
        const auto runs = runs_of(recorder->heard());
        EXPECT_EQ(runs.front().value, 0);
        EXPECT_GT(runs.back().value, moved);
        EXPECT_LE(source.next(), runs.back().value + runs.back().length + tenth);
        EXPECT_TRUE(source.lost().empty());
    }

    TEST(speaker_output, a_removed_sink_and_an_ended_server_are_no_device) {
        const auto info = media::sound_info{};
        REI_RECORD_OR_SKIP(recorder, info);

        const auto tenth = std::int64_t{info.rate / 10} * info.channels.count;
        const auto abandoned = std::atomic<bool>{false};
        auto first = tests::source{info};
        auto removed = detail::system_output::open(info, first.feed(), abandoned);
        ASSERT_TRUE(removed) << removed.error();
        ASSERT_TRUE(removed->start());
        ASSERT_TRUE(reaches(*recorder, tenth));

        ASSERT_EQ(std::system("pactl unload-module module-null-sink"), 0);
        ASSERT_TRUE(eventually([&] -> bool { return !first.lost().empty(); }));
        EXPECT_EQ(first.lost().front().code(), media::error_code::no_device);
        EXPECT_TRUE(first.lost().front().detail().contains("no sink")) << first.lost().front();
        const auto restarted = removed->start();
        ASSERT_FALSE(restarted);
        EXPECT_EQ(restarted.error().code(), media::error_code::no_device);

        auto second = tests::source{info};
        const auto nowhere = detail::system_output::open(info, second.feed(), abandoned);
        ASSERT_FALSE(nowhere);
        EXPECT_EQ(nowhere.error().code(), media::error_code::no_device);
        EXPECT_TRUE(nowhere.error().detail().contains("no sink")) << nowhere.error();

        ASSERT_EQ(std::system("pactl load-module module-null-sink > /dev/null"), 0);
        auto ended = detail::system_output::open(info, second.feed(), abandoned);
        ASSERT_TRUE(ended) << ended.error();
        recorder = std::unexpected(std::string{"ended"});
        ASSERT_TRUE(eventually([&] -> bool { return !second.lost().empty(); }));
        EXPECT_EQ(second.lost().front().code(), media::error_code::no_device);
        EXPECT_TRUE(second.lost().front().detail().contains("no PulseAudio server")) << second.lost().front();
        EXPECT_EQ(first.lost().size(), 1uz);
        EXPECT_EQ(second.lost().size(), 1uz);
    }
} // namespace rei::media::tests
