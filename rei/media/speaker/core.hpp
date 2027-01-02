#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/resample.hpp"
#include "rei/media/speaker.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::detail {
    template <typename ValueType>
        requires(std::has_unique_object_representations_v<ValueType>)
    class published {
      private:
        using words = std::array<std::uint64_t, sizeof(ValueType) / sizeof(std::uint64_t)>;

        std::array<std::atomic<std::uint64_t>, std::tuple_size_v<words>> m_words{};
        std::atomic<std::uint64_t> m_version;

      public:
        auto store(const ValueType& value) noexcept -> void {
            const auto given = std::bit_cast<words>(value);
            const auto version = m_version.load();
            m_version = version + 1;
            for (auto i = 0uz; i < given.size(); i++) {
                m_words[i] = given[i];
            }

            m_version = version + 2;
        }

        [[nodiscard]] auto load() const noexcept -> ValueType {
            auto taken = words{};
            while (true) {
                const auto version = m_version.load();
                for (auto i = 0uz; i < taken.size(); i++) {
                    taken[i] = m_words[i];
                }
                if (version % 2 == 0 && version == m_version) {
                    return std::bit_cast<ValueType>(taken);
                }

                std::this_thread::yield();
            }
        }
    };

    class gate {
      private:
        std::atomic<bool> m_open{false};
        std::atomic<bool> m_inside{false};

      public:
        [[nodiscard]] auto enter() noexcept -> bool {
            m_inside = true;
            const auto entered = m_open.load();
            m_inside = entered;
            return entered;
        }

        auto leave() noexcept -> void { m_inside = false; }
        auto open() noexcept -> void { m_open = true; }

        auto wait_until_empty() const noexcept -> void {
            while (m_inside) {
                std::this_thread::yield();
            }
        }

        auto close() noexcept -> void {
            m_open = false;
            wait_until_empty();
        }
    };

    template <typename ItemType, std::size_t most> struct recent {
        std::uint64_t count{};
        std::array<ItemType, most> items{};

        auto add(const ItemType& item) noexcept -> void {
            if (count == most) {
                std::shift_left(items.begin(), items.end(), 1);
                count--;
            }

            items[count] = item;
            count++;
        }

        [[nodiscard]] auto last() noexcept -> ItemType& { return items[count - 1]; }
        [[nodiscard]] auto all() const noexcept -> std::span<const ItemType> {
            return std::span{items}.first(count);
        }
    };

    struct moment {
        media::ticks sample{};
        bool sounding{};
    };

    struct output_clock {
        struct piece {
            media::ticks output{};
            media::ticks sample{};
        };

        detail::speaker_time since{};
        detail::speaker_time due{};
        media::ticks output{};
        media::ticks rate{};
        media::ticks asked{};
        media::ticks end{};
        detail::recent<output_clock::piece, 32> pieces{};

        auto hand_over(media::ticks first, media::ticks wanted, media::ticks given) noexcept -> void;
        [[nodiscard]] auto during(media::ticks taken) const noexcept -> detail::moment;
        [[nodiscard]] auto heard(detail::speaker_time now) const noexcept -> detail::moment;
    };

    struct source_places {
        struct passage {
            media::ticks first{};
            media::ticks place{};
            media::ticks length{};
        };

        detail::recent<source_places::passage, 4> passages{};

        [[nodiscard]] auto place(detail::moment heard) const noexcept -> media::ticks;
    };

    enum class speaker_task : std::uint8_t { open, close, start, stop, flush, read, wait, sleep };

    class speaker_core {
      private:
        enum class output_state : std::uint8_t { closed, stopped, started };

        struct finish {
            media::ticks sample{};
            std::optional<rei::error> error{};
        };

        const detail::speaker_source m_source;
        const media::time_base m_base;
        const media::ticks m_block;
        const media::ticks m_capacity;

        mutable std::mutex m_mutex;
        std::atomic<media::speaker_state> m_state{media::speaker_state::paused};
        std::optional<rei::error> m_error;
        output_state m_output{output_state::closed};
        bool m_changed{};
        bool m_counted{};
        std::optional<media::ticks> m_next;

        std::uint64_t m_seeks{};
        std::optional<media::ticks> m_target;
        media::ticks m_round{};
        media::ticks m_end{};
        std::optional<speaker_core::finish> m_finish;
        std::deque<media::ticks> m_rounds;
        std::vector<float> m_input;
        std::vector<float> m_kept;
        std::optional<media::resampler> m_mixer;
        std::vector<float> m_mixed;

        detail::gate m_gate;
        std::size_t m_channels{};
        std::vector<float> m_ring;
        std::vector<std::uint8_t> m_starts;
        float m_gain{};
        std::atomic<media::ticks> m_written;
        std::atomic<media::ticks> m_handed;
        std::atomic<float> m_volume{1.0f};
        std::atomic<bool> m_looped{false};

        detail::published<detail::output_clock> m_clock;
        detail::published<detail::source_places> m_places;
        mutable std::atomic<media::ticks> m_furthest;

        [[nodiscard]] auto _plays() const noexcept -> bool;
        [[nodiscard]] auto _first_kept() const noexcept -> media::ticks;
        [[nodiscard]] auto _furthest(detail::moment heard) const noexcept -> detail::moment;
        [[nodiscard]] auto _heard(detail::speaker_time now) const noexcept -> detail::moment;
        auto _observe(detail::speaker_time now) -> void;
        auto _fail(rei::error error) -> void;
        auto _begin(media::ticks place) -> void;
        auto _next_round() -> void;
        auto _stand_at(media::ticks sample) -> void;
        auto _run(media::ticks first) -> void;
        auto _push() -> void;

      public:
        static constexpr auto block_time = std::chrono::milliseconds{20};

        explicit speaker_core(detail::speaker_source source);

        auto play(detail::speaker_time now) -> void;
        auto pause(detail::speaker_time now) -> void;
        auto seek(std::chrono::nanoseconds time, detail::speaker_time now) -> void;

        [[nodiscard]] auto volume() const noexcept -> float;
        [[nodiscard]] auto volume(float volume) -> std::expected<void, rei::error>;
        [[nodiscard]] auto looped() const noexcept -> bool;
        auto looped(bool looped) -> void;

        [[nodiscard]] auto info() const noexcept -> const media::sound_info&;
        [[nodiscard]] auto state(detail::speaker_time now) -> media::speaker_state;
        [[nodiscard]] auto position(detail::speaker_time now) const noexcept -> std::chrono::nanoseconds;
        [[nodiscard]] auto error() const -> std::optional<rei::error>;

        auto fill(std::span<float> into) noexcept -> void;
        auto heard(media::ticks sample, detail::speaker_time due) noexcept -> void;
        auto changed(std::optional<rei::error> lost, detail::speaker_time now) -> void;

        [[nodiscard]] auto next(detail::speaker_time now) -> detail::speaker_task;
        auto opened(const std::expected<media::channel_layout, rei::error>& channels) -> void;
        auto closed() -> void;
        auto started(const std::expected<void, rei::error>& result) -> void;
        auto stopped(media::ticks dropped, detail::speaker_time now) -> void;
        auto flushed() -> void;
        auto read() -> void;
    };
} // namespace rei::media::detail
