#include <array>
#include <chrono>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/audio/core.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker.hpp"
#include "rei/media/tests/hand_output.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        using namespace std::chrono_literals;
        using media::speaker_state;

        class counting_source {
          private:
            media::sound_info m_info{};
            media::ticks m_length{};
            media::ticks m_place{};

          public:
            explicit counting_source(media::ticks length, media::ticks place = 0,
                                     const media::sound_info& info = {})
                : m_info(info), m_length(length), m_place(place) {}

            [[nodiscard]] auto info() const noexcept -> const media::sound_info& { return m_info; }
            [[nodiscard]] auto position() const noexcept -> std::chrono::nanoseconds {
                return media::time_base{.denominator = m_info.rate}.to_duration(m_place);
            }

            auto read(std::span<float> into) -> std::expected<std::size_t, rei::error> {
                auto count = 0uz;
                for (; count < into.size() && m_place < m_length; count += 2) {
                    m_place++;
                    into[count] = static_cast<float>(m_place);
                    into[count + 1] = -static_cast<float>(m_place);
                }

                return count;
            }

            auto seek(std::chrono::nanoseconds time) -> std::expected<void, rei::error> {
                m_place = media::time_base{.denominator = m_info.rate}.to_ticks(time);
                return {};
            }
        };

        template <typename Condition> auto eventually(const Condition& condition) -> bool {
            const auto limit = std::chrono::steady_clock::now() + 20s;
            while (!condition()) {
                if (std::chrono::steady_clock::now() > limit) {
                    return false;
                }

                std::this_thread::sleep_for(1ms);
            }

            return true;
        }

        struct stretch {
            media::ticks first{};
            media::ticks last{};
        };

        auto stretches(const tests::hand_output& output) -> std::vector<tests::stretch> {
            auto found = std::vector<tests::stretch>{};
            const auto heard = output.heard();
            for (auto i = 0uz; i < heard.size(); i += 2) {
                const auto number = static_cast<media::ticks>(heard[i]);
                EXPECT_EQ(heard[i + 1], -heard[i]);
                if (number == 0) {
                    continue;
                }
                if (found.empty() || found.back().last + 1 != number) {
                    found.push_back({.first = number});
                }

                found.back().last = number;
            }

            return found;
        }

        class speaker_thread : public testing::Test {
          private:
          protected:
            tests::hand_desk& m_desk{tests::hand_desk::shared()};

            auto SetUp() -> void override { m_desk.clear(); }

            [[nodiscard]] auto _output(std::size_t number) const -> std::shared_ptr<tests::hand_output> {
                EXPECT_TRUE(eventually([&] -> bool { return m_desk.outputs().size() > number; }));
                return m_desk.outputs().at(number);
            }

            static auto _hear(tests::hand_output& output, media::ticks last) -> void {
                EXPECT_TRUE(eventually([&] -> bool {
                    output.take(480);
                    const auto heard = stretches(output);
                    return !heard.empty() && heard.back().last >= last;
                }));
            }
        };

        TEST_F(speaker_thread, plays_a_source_to_its_end) {
            auto speaker = media::speaker::make(counting_source{30'000});
            ASSERT_TRUE(speaker);
            speaker->play();
            const auto output = _output(0);
            const auto listener = std::jthread{[&] -> void { _hear(*output, 30'000); }};

            auto before = 0ns;
            EXPECT_TRUE(eventually([&] -> bool {
                const auto position = speaker->position();
                EXPECT_GE(position, before);
                before = position;
                return speaker->state() == speaker_state::ended;
            }));
            EXPECT_EQ(speaker->position(), 625ms);
            EXPECT_TRUE(eventually([&] -> bool { return output->stops == 1; }));

            EXPECT_EQ(output->heard().front(), 1.0f);
            const auto heard = stretches(*output);
            ASSERT_EQ(heard.size(), 1uz);
            EXPECT_EQ(heard[0].first, 1);
            EXPECT_EQ(heard[0].last, 30'000);
        }

        TEST_F(speaker_thread, plays_a_sound_from_where_it_was_sought_to_its_end) {
            auto samples = std::vector<float>{};
            for (auto i = 0uz; i < 30'000uz; i++) {
                const auto number = static_cast<float>(i + 1);
                samples.append_range(std::array{number, -number});
            }
            auto sound = media::sound::make({}, std::move(samples));
            ASSERT_TRUE(sound);
            auto speaker = media::speaker::make(*std::move(sound));
            ASSERT_TRUE(speaker);
            speaker->seek(500ms);
            speaker->play();
            const auto output = _output(0);
            _hear(*output, 30'000);

            EXPECT_TRUE(eventually([&] -> bool { return speaker->state() == speaker_state::ended; }));
            EXPECT_EQ(speaker->position(), 625ms);
            const auto heard = stretches(*output);
            ASSERT_EQ(heard.size(), 1uz);
            EXPECT_EQ(heard[0].first, 24'001);
            EXPECT_EQ(heard[0].last, 30'000);
        }

        TEST_F(speaker_thread, a_pause_and_a_seek_reach_the_output_and_lose_no_sample) {
            auto speaker = media::speaker::make(counting_source{1'000'000});
            ASSERT_TRUE(speaker);
            speaker->play();
            const auto output = _output(0);
            _hear(*output, 20'000);

            output->dropped = 1'000;
            speaker->pause();
            const auto place = speaker->position();
            EXPECT_TRUE(eventually([&] -> bool { return output->stops == 1; }));
            EXPECT_EQ(speaker->state(), speaker_state::paused);
            EXPECT_EQ(speaker->position(), place);

            speaker->play();
            _hear(*output, 40'000);
            speaker->seek(10s);
            EXPECT_GE(speaker->position(), 10s);
            _hear(*output, 500'000);
            const auto heard = stretches(*output);
            ASSERT_EQ(heard.size(), 2uz);
            EXPECT_EQ(heard[0].first, 1);
            EXPECT_GE(heard[0].last, 40'000);
            EXPECT_EQ(heard[1].first, 480'001);
            EXPECT_EQ(output->flushes, 2uz);
        }

        TEST_F(speaker_thread, a_lost_output_fails_and_play_goes_on_with_another_one) {
            const auto no_device = rei::error{media::error_code::no_device};
            auto speaker = media::speaker::make(counting_source{1'000'000});
            ASSERT_TRUE(speaker);
            speaker->play();
            const auto lost = _output(0);
            _hear(*lost, 20'000);

            lost->change(no_device);
            EXPECT_EQ(speaker->state(), speaker_state::failed);
            EXPECT_EQ(speaker->error(), no_device);
            const auto place = speaker->position();
            EXPECT_TRUE(eventually([&] -> bool { return lost->closed; }));

            m_desk.answers({.open = std::unexpected(no_device)});
            speaker->play();
            EXPECT_TRUE(eventually([&] -> bool { return speaker->state() == speaker_state::failed; }));
            EXPECT_EQ(m_desk.asked, 2uz);
            EXPECT_EQ(speaker->position(), place);

            m_desk.answers({});
            speaker->play();
            const auto next = _output(1);
            _hear(*next, 40'000);
            const auto heard = stretches(*next);
            ASSERT_EQ(heard.size(), 1uz);
            EXPECT_EQ(heard[0].first, media::time_base{.denominator = 48'000}.to_ticks(place) + 1);

            speaker->pause();
            EXPECT_TRUE(eventually([&] -> bool { return next->stops == 1; }));
            next->change(std::nullopt);
            EXPECT_TRUE(eventually([&] -> bool { return next->closed; }));
            EXPECT_EQ(speaker->state(), speaker_state::paused);
            EXPECT_EQ(m_desk.asked, 3uz);
        }

        TEST_F(speaker_thread, ends_at_once_while_its_output_hangs_in_open) {
            m_desk.answers({.hangs = true});
            auto speaker = media::speaker::make(counting_source{1'000'000})
                               .transform([](media::speaker made) -> std::optional<media::speaker> {
                                   return std::optional{std::move(made)};
                               });
            ASSERT_TRUE(speaker);
            (*speaker)->play();
            EXPECT_TRUE(eventually([&] -> bool { return m_desk.asked == 1; }));

            const auto begun = std::chrono::steady_clock::now();
            speaker->reset();
            EXPECT_LT(std::chrono::steady_clock::now() - begun, 2s);
        }

        TEST_F(speaker_thread, starts_where_its_source_is_and_refuses_one_without_a_sound) {
            auto speaker = media::speaker::make(counting_source{2'000'000, 1'440'000});
            ASSERT_TRUE(speaker);
            EXPECT_EQ(speaker->position(), 30s);
            speaker->play();
            const auto output = _output(0);
            _hear(*output, 1'450'000);
            EXPECT_EQ(stretches(*output).front().first, 1'440'001);

            for (const auto& info : {
                     media::sound_info{.rate = 0},
                     media::sound_info{.channels = {.count = 0, .speakers = 0}},
                 }) {
                const auto refused = media::speaker::make(counting_source{1, 0, info});
                ASSERT_FALSE(refused);
                EXPECT_EQ(refused.error().code(), media::error_code::invalid_argument);
            }

            for (const auto& named : {media::mono, media::surround_5_1}) {
                const auto made = media::speaker::make(
                    counting_source{1, 0, {.channels = {.count = named.count, .speakers = 0}}});
                ASSERT_TRUE(made);
                EXPECT_EQ(made->info().channels, named);
            }
        }
    } // namespace
} // namespace rei::media::tests
