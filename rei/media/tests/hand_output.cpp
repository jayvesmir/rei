#include "rei/media/tests/hand_output.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    namespace {
        constexpr auto first_block = media::ticks{100};
        constexpr auto long_ago = std::chrono::hours{1};
    } // namespace

    hand_output::hand_output(detail::speaker_feed feed, tests::hand_answers answers)
        : m_feed(std::move(feed)), m_answers(std::move(answers)) {}

    auto hand_output::_take(media::ticks length) -> void {
        const auto before = m_heard.size();
        m_heard.resize(before + (static_cast<std::size_t>(length) * m_answers.open->count));
        m_feed.fill(std::span{m_heard}.subspan(before));
        m_feed.heard(m_asked, std::chrono::steady_clock::now() - long_ago);
        m_asked += length;
    }

    auto hand_output::channels() const noexcept -> const media::channel_layout& {
        return *m_answers.open;
    }

    auto hand_output::start() -> std::expected<void, rei::error> {
        const auto lock = std::scoped_lock{m_mutex};
        EXPECT_EQ(std::this_thread::get_id(), m_thread);
        EXPECT_FALSE(m_started);
        starts++;
        if (m_answers.start) {
            m_started = true;
            _take(first_block);
        }

        return m_answers.start;
    }

    auto hand_output::stop() -> media::ticks {
        const auto lock = std::scoped_lock{m_mutex};
        EXPECT_EQ(std::this_thread::get_id(), m_thread);
        EXPECT_TRUE(m_started);
        stops++;
        m_started = false;
        const auto unheard = dropped.exchange(0);
        m_heard.resize(m_heard.size() - (static_cast<std::size_t>(unheard) * m_answers.open->count));
        return unheard;
    }

    auto hand_output::flush() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        EXPECT_EQ(std::this_thread::get_id(), m_thread);
        EXPECT_FALSE(m_started);
        flushes++;
        m_asked = 0;
    }

    auto hand_output::close() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        EXPECT_EQ(std::this_thread::get_id(), m_thread);
        m_started = false;
        closed = true;
    }

    auto hand_output::take(media::ticks length) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        if (m_started) {
            _take(length);
        }
    }

    auto hand_output::change(std::optional<rei::error> lost) const -> void {
        m_feed.changed(std::move(lost));
    }

    auto hand_output::heard() const -> std::vector<float> {
        const auto lock = std::scoped_lock{m_mutex};
        return m_heard;
    }

    auto hand_desk::shared() -> tests::hand_desk& {
        static auto desk = tests::hand_desk{};
        return desk;
    }

    auto hand_desk::clear() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_answers = {};
        m_outputs.clear();
        asked = 0;
    }

    auto hand_desk::answers() const -> tests::hand_answers {
        const auto lock = std::scoped_lock{m_mutex};
        return m_answers;
    }

    auto hand_desk::answers(const tests::hand_answers& answers) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_answers = answers;
    }

    auto hand_desk::outputs() const -> std::vector<std::shared_ptr<tests::hand_output>> {
        const auto lock = std::scoped_lock{m_mutex};
        return m_outputs;
    }

    auto hand_desk::add(std::shared_ptr<tests::hand_output> output) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_outputs.push_back(std::move(output));
    }
} // namespace rei::media::tests

namespace rei::media::detail {
    struct system_output::state_type {
        std::shared_ptr<tests::hand_output> output;
    };

    system_output::system_output(std::unique_ptr<state_type> state) noexcept : m_state(std::move(state)) {}

    system_output::system_output(system_output&& other) noexcept = default;
    auto system_output::operator=(system_output&& other) noexcept -> system_output& = default;

    system_output::~system_output() {
        if (m_state) {
            m_state->output->close();
        }
    }

    auto system_output::open(const media::sound_info& /*info*/, detail::speaker_feed feed,
                             const std::atomic<bool>& abandoned)
        -> std::expected<detail::system_output, rei::error> {
        auto& desk = tests::hand_desk::shared();
        const auto answers = desk.answers();
        desk.asked++;
        for (auto i = 0; answers.hangs && !abandoned && i < 5'000; i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        if (answers.hangs || !answers.open) {
            return std::unexpected(answers.open ? rei::error{media::error_code::no_device}
                                                : answers.open.error());
        }

        auto output = std::make_shared<tests::hand_output>(std::move(feed), answers);
        desk.add(output);
        return system_output{std::make_unique<state_type>(std::move(output))};
    }

    auto system_output::channels() const noexcept -> const media::channel_layout& {
        return m_state->output->channels();
    }

    auto system_output::start() -> std::expected<void, rei::error> {
        return m_state->output->start();
    }

    auto system_output::stop() -> media::ticks {
        return m_state->output->stop();
    }

    auto system_output::flush() -> void {
        m_state->output->flush();
    }
} // namespace rei::media::detail
