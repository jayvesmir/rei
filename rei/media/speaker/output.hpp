#pragma once

#include <atomic>
#include <chrono>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::detail {
    using speaker_time = std::chrono::steady_clock::time_point;

    struct speaker_feed {
        std::function<auto(std::span<float> into)->void> fill;
        std::function<auto(media::ticks sample, detail::speaker_time due)->void> heard;
        std::function<auto(std::optional<rei::error> lost)->void> changed;
    };

    class system_output {
      private:
        struct state_type;

        std::unique_ptr<state_type> m_state;

        explicit system_output(std::unique_ptr<state_type> state) noexcept;

      public:
        [[nodiscard]] static auto open(const media::sound_info& info, detail::speaker_feed feed,
                                       const std::atomic<bool>& abandoned)
            -> std::expected<detail::system_output, rei::error>;

        system_output(const system_output& other) = delete;
        system_output(system_output&& other) noexcept;
        auto operator=(const system_output& other) -> system_output& = delete;
        auto operator=(system_output&& other) noexcept -> system_output&;
        ~system_output();

        [[nodiscard]] auto channels() const noexcept -> const media::channel_layout&;

        [[nodiscard]] auto start() -> std::expected<void, rei::error>;
        [[nodiscard]] auto stop() -> media::ticks;
        auto flush() -> void;
    };
} // namespace rei::media::detail
