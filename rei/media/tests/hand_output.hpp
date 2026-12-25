#pragma once

#include <atomic>
#include <cstddef>
#include <expected>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::tests {
    struct hand_answers {
        std::expected<media::channel_layout, rei::error> open{media::stereo};
        std::expected<void, rei::error> start{};
        bool hangs{false};
    };

    class hand_output {
      private:
        const detail::speaker_feed m_feed;
        const tests::hand_answers m_answers;
        const std::thread::id m_thread{std::this_thread::get_id()};

        mutable std::mutex m_mutex;
        std::vector<float> m_heard;
        media::ticks m_asked{};
        bool m_started{false};

        auto _take(media::ticks length) -> void;

      public:
        std::atomic<std::size_t> starts;
        std::atomic<std::size_t> stops;
        std::atomic<std::size_t> flushes;
        std::atomic<media::ticks> dropped;
        std::atomic<bool> closed{false};

        hand_output(detail::speaker_feed feed, tests::hand_answers answers);

        [[nodiscard]] auto channels() const noexcept -> const media::channel_layout&;
        [[nodiscard]] auto start() -> std::expected<void, rei::error>;
        [[nodiscard]] auto stop() -> media::ticks;
        auto flush() -> void;
        auto close() -> void;

        auto take(media::ticks length) -> void;
        auto change(std::optional<rei::error> lost) const -> void;
        [[nodiscard]] auto heard() const -> std::vector<float>;
    };

    class hand_desk {
      private:
        mutable std::mutex m_mutex;
        tests::hand_answers m_answers;
        std::vector<std::shared_ptr<tests::hand_output>> m_outputs;

      public:
        std::atomic<std::size_t> asked;

        [[nodiscard]] static auto shared() -> tests::hand_desk&;

        auto clear() -> void;
        [[nodiscard]] auto answers() const -> tests::hand_answers;
        auto answers(const tests::hand_answers& answers) -> void;
        [[nodiscard]] auto outputs() const -> std::vector<std::shared_ptr<tests::hand_output>>;
        auto add(std::shared_ptr<tests::hand_output> output) -> void;
    };
} // namespace rei::media::tests
