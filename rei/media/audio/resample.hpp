#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    class resampler {
      private:
        media::sound_info m_from;
        media::sound_info m_into;
        std::vector<float> m_mix;
        std::vector<float> m_mixed;
        std::uint64_t m_up{1};
        std::uint64_t m_down{1};
        std::int64_t m_reach{};
        std::vector<float> m_rows;
        std::vector<float> m_kernel;
        double m_density{};
        std::vector<float> m_row;
        std::vector<std::vector<float>> m_history;
        std::int64_t m_first{};
        std::int64_t m_received{};
        std::int64_t m_index{};
        std::uint64_t m_phase{};
        std::int64_t m_produced{};

        resampler(const media::sound_info& from, const media::sound_info& into) noexcept;

        [[nodiscard]] auto _resamples() const noexcept -> bool;
        auto _design() -> void;
        auto _mix(std::span<const float> input) -> std::span<const float>;
        auto _hold(std::span<const float> input, std::size_t zeros) -> void;
        auto _row(std::uint64_t phase) -> std::span<const float>;
        auto _produce(std::int64_t last, std::vector<float>& into) -> void;

      public:
        struct start {
            media::ticks input{};
            media::ticks output{};
        };

        [[nodiscard]] static auto make(const media::sound_info& from, const media::sound_info& into)
            -> std::expected<media::resampler, rei::error>;

        [[nodiscard]] auto from() const noexcept -> const media::sound_info&;
        [[nodiscard]] auto into() const noexcept -> const media::sound_info&;
        [[nodiscard]] auto start_before(media::ticks output) const noexcept -> resampler::start;

        [[nodiscard]] auto convert(std::span<const float> input, std::vector<float>& into)
            -> std::expected<void, rei::error>;
        auto flush(std::vector<float>& into) -> void;
        auto reset() -> void;
    };
} // namespace rei::media
