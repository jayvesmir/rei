#include "rei/media/speaker/core.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <iterator>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/resample.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/speaker.hpp"
#include "rei/media/speaker/output.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::detail {
    namespace {
        constexpr auto queued_blocks = media::ticks{10};
        constexpr auto heard_blocks_kept = media::ticks{5};
        constexpr auto ramps_per_second = 100.0f;
    } // namespace

    auto output_clock::hand_over(media::ticks first, media::ticks wanted, media::ticks given) noexcept
        -> void {
        const auto& last = pieces.last();
        if (given > 0 && last.output + (first - last.sample) != asked) {
            pieces.add({.output = asked, .sample = first});
        }

        asked += wanted;
        end = first + given;
    }

    auto output_clock::during(media::ticks taken) const noexcept -> detail::moment {
        const auto all = pieces.all();
        const auto after = std::ranges::upper_bound(all, taken, {}, &output_clock::piece::output);
        if (after == all.begin()) {
            return {.sample = all.front().sample};
        }

        const auto& piece = *std::prev(after);
        const auto sample = piece.sample + (taken - piece.output);
        const auto until = after == all.end() ? end : after->sample;
        return {.sample = std::min(sample, until), .sounding = sample < until};
    }

    auto output_clock::heard(detail::speaker_time now) const noexcept -> detail::moment {
        if (rate == 0) {
            return {.sample = during(output).sample};
        }

        const auto base = media::time_base{.denominator = static_cast<std::uint32_t>(rate)};
        return during(output + base.to_ticks(now - due));
    }

    auto source_places::place(detail::moment heard) const noexcept -> media::ticks {
        const auto all = passages.all();
        const auto sample = heard.sounding ? heard.sample : heard.sample - 1;
        const auto after = std::ranges::upper_bound(all, sample, {}, &source_places::passage::first);
        if (after == all.begin()) {
            return all.front().place;
        }

        const auto& passage = *std::prev(after);
        const auto place = passage.place + ((sample - passage.first) % passage.length);
        return heard.sounding ? place : place + 1;
    }

    speaker_core::speaker_core(detail::speaker_source source)
        : m_source(std::move(source)), m_base{.denominator = m_source.info.rate},
          m_block(std::max(m_base.to_ticks(block_time), media::ticks{1})),
          m_capacity(m_block * queued_blocks),
          m_input(static_cast<std::size_t>(m_block) * m_source.info.channels.count) {
        _run(0);
        _begin(m_base.to_ticks(m_source.position));
    }

    auto speaker_core::_plays() const noexcept -> bool {
        const auto state = m_state.load();
        return state == media::speaker_state::starting || state == media::speaker_state::playing;
    }

    auto speaker_core::_first_kept() const noexcept -> media::ticks {
        return m_end - static_cast<media::ticks>(m_kept.size() / m_source.info.channels.count);
    }

    auto speaker_core::_furthest(detail::moment heard) const noexcept -> detail::moment {
        const auto reached = (heard.sample * 2) + (heard.sounding ? 1 : 0);
        auto furthest = m_furthest.load();
        while (furthest < reached && !m_furthest.compare_exchange_weak(furthest, reached)) {
        }

        furthest = std::max(furthest, reached);
        return {.sample = furthest / 2, .sounding = furthest % 2 != 0};
    }

    auto speaker_core::_heard(detail::speaker_time now) const noexcept -> detail::moment {
        return _furthest(_plays() ? m_clock.load().heard(now) : detail::moment{});
    }

    auto speaker_core::_observe(detail::speaker_time now) -> void {
        if (!_plays()) {
            return;
        }

        const auto heard = _heard(now);
        if (const auto clock = m_clock.load(); !m_next && clock.rate != 0 && now >= clock.since) {
            m_state = media::speaker_state::playing;
        }

        auto over = m_finish;
        if (!m_looped && !m_rounds.empty()) {
            m_gate.wait_until_empty();
            const auto round = std::ranges::lower_bound(m_rounds, m_handed.load());
            if (round != m_rounds.end()) {
                over = finish{.sample = *round};
            }
        }
        if (!over || heard.sample < over->sample) {
            return;
        }

        m_finish.reset();
        if (over->error) {
            _fail(*std::move(over->error));
        } else {
            m_gate.close();
            m_state = media::speaker_state::ended;
        }
    }

    auto speaker_core::_fail(rei::error error) -> void {
        if (m_state != media::speaker_state::ended && m_state != media::speaker_state::failed) {
            m_error = std::move(error);
            m_state = media::speaker_state::failed;
        }
    }

    auto speaker_core::_begin(media::ticks place) -> void {
        m_seeks++;
        m_target = place;
        m_next = m_end;
        m_round = m_end;
        m_finish.reset();
        m_rounds.clear();
        m_kept.clear();

        auto places = detail::source_places{};
        places.passages.add({.first = m_end, .place = place});
        m_places.store(places);
        static_cast<void>(_furthest({.sample = m_end}));
    }

    auto speaker_core::_next_round() -> void {
        auto places = m_places.load();
        const auto& last = places.passages.last();
        if (last.place != 0 || last.length != m_end - m_round) {
            places.passages.add({.first = m_end});
            m_places.store(places);
        }

        m_target = 0;
        m_round = m_end;
        m_rounds.push_back(m_end);
        m_finish.reset();
    }

    auto speaker_core::_stand_at(media::ticks sample) -> void {
        auto clock = detail::output_clock{.end = sample};
        clock.pieces.add({.sample = sample});
        m_clock.store(clock);
    }

    auto speaker_core::_run(media::ticks first) -> void {
        m_next.reset();
        m_written = first;
        m_handed = first;
        m_gain = m_volume;
        _stand_at(first);
    }

    auto speaker_core::_push() -> void {
        const auto written = m_written.load();
        const auto count =
            static_cast<std::size_t>(std::min(m_end - written, m_capacity - (written - m_handed)));
        const auto channels = std::size_t{m_source.info.channels.count};
        const auto passed = static_cast<std::size_t>(written - _first_kept());
        auto samples = std::span<const float>{m_kept}.subspan(passed * channels, count * channels);
        if (m_mixer) {
            static_cast<void>(m_mixer->convert(samples, m_mixed));
            samples = m_mixed;
        }

        for (auto i = 0uz; i < count; i++) {
            const auto number = written + static_cast<media::ticks>(i);
            const auto slot = static_cast<std::size_t>(number % m_capacity);
            std::ranges::copy(samples.subspan(i * m_channels, m_channels),
                              std::span{m_ring}.subspan(slot * m_channels).begin());
            m_starts[slot] = std::ranges::binary_search(m_rounds, number) ? 1 : 0;
        }

        m_written = written + static_cast<media::ticks>(count);
    }

    auto speaker_core::play(detail::speaker_time now) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        _observe(now);
        if (_plays()) {
            return;
        }
        if (m_state == media::speaker_state::ended) {
            _begin(0);
        }

        m_error.reset();
        m_state = media::speaker_state::starting;
    }

    auto speaker_core::pause(detail::speaker_time now) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        _observe(now);
        if (_plays()) {
            m_state = media::speaker_state::paused;
        }
    }

    auto speaker_core::seek(std::chrono::nanoseconds time, detail::speaker_time now) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        _observe(now);
        _begin(m_base.to_ticks(std::max(time, std::chrono::nanoseconds{})));
        if (m_state == media::speaker_state::playing) {
            m_state = media::speaker_state::starting;
        } else if (m_state == media::speaker_state::ended) {
            m_state = media::speaker_state::paused;
        }
    }

    auto speaker_core::volume() const noexcept -> float {
        return m_volume;
    }

    auto speaker_core::volume(float volume) -> std::expected<void, rei::error> {
        if (std::isnan(volume) || volume < 0.0f || volume > 1.0f) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a volume is from 0 to 1, not {}", volume),
            });
        }

        m_volume = volume;
        return {};
    }

    auto speaker_core::looped() const noexcept -> bool {
        return m_looped;
    }

    auto speaker_core::looped(bool looped) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_looped = looped;
        if (looped && m_finish && !m_finish->error) {
            _next_round();
        }
    }

    auto speaker_core::info() const noexcept -> const media::sound_info& {
        return m_source.info;
    }

    auto speaker_core::state(detail::speaker_time now) -> media::speaker_state {
        const auto lock = std::scoped_lock{m_mutex};
        _observe(now);
        return m_state;
    }

    auto speaker_core::position(detail::speaker_time now) const noexcept -> std::chrono::nanoseconds {
        const auto heard = _heard(now);
        return m_base.to_duration(m_places.load().place(heard));
    }

    auto speaker_core::error() const -> std::optional<rei::error> {
        const auto lock = std::scoped_lock{m_mutex};
        return m_error;
    }

    auto speaker_core::fill(std::span<float> into) noexcept -> void {
        std::ranges::fill(into, 0.0f);
        if (!m_gate.enter()) {
            return;
        }

        const auto wanted = static_cast<media::ticks>(into.size() / m_channels);
        const auto first = m_handed.load();
        const auto available = std::min(wanted, m_written - first);
        const auto volume = m_volume.load();
        const auto step = ramps_per_second / static_cast<float>(m_source.info.rate);
        auto given = media::ticks{};
        for (; given < available; given++) {
            const auto slot = static_cast<std::size_t>((first + given) % m_capacity);
            if (m_starts[slot] != 0 && !m_looped) {
                break;
            }

            m_gain = volume > m_gain ? std::min(m_gain + step, volume) : std::max(m_gain - step, volume);
            const auto from = std::span{m_ring}.subspan(slot * m_channels, m_channels);
            const auto sample = into.subspan(static_cast<std::size_t>(given) * m_channels, m_channels);
            for (auto channel = 0uz; channel < m_channels; channel++) {
                sample[channel] = from[channel] * m_gain;
            }
        }

        auto clock = m_clock.load();
        clock.hand_over(first, wanted, given);
        m_clock.store(clock);
        m_handed = first + given;
        m_gate.leave();
    }

    auto speaker_core::heard(media::ticks sample, detail::speaker_time due) noexcept -> void {
        if (!m_gate.enter()) {
            return;
        }

        auto clock = m_clock.load();
        if (clock.rate == 0) {
            clock.since = due;
        }

        clock.due = due;
        clock.output = sample;
        clock.rate = m_source.info.rate;
        m_clock.store(clock);
        m_gate.leave();
    }

    auto speaker_core::changed(std::optional<rei::error> lost, detail::speaker_time now) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        _observe(now);
        if (lost && !m_changed) {
            _fail(*std::move(lost));
            m_gate.close();
            _stand_at(_furthest({}).sample);
        }

        m_changed = true;
    }

    auto speaker_core::next(detail::speaker_time now) -> detail::speaker_task {
        const auto lock = std::scoped_lock{m_mutex};
        _observe(now);

        const auto plays = _plays();
        if (m_output == output_state::started && (!plays || m_changed || m_next)) {
            return speaker_task::stop;
        }
        if (m_output == output_state::stopped && m_changed) {
            return speaker_task::close;
        }
        if (!plays) {
            return speaker_task::sleep;
        }
        if (m_output == output_state::closed) {
            m_changed = false;
            return speaker_task::open;
        }
        if (m_next && m_counted) {
            return speaker_task::flush;
        }
        if (m_next) {
            _run(*m_next);
        }

        _push();
        if (!m_finish && m_end - m_handed + m_block <= m_capacity) {
            return speaker_task::read;
        }
        if (m_output == output_state::stopped) {
            m_counted = true;
            m_gate.open();
            return speaker_task::start;
        }

        return speaker_task::wait;
    }

    auto speaker_core::opened(const std::expected<media::channel_layout, rei::error>& channels) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        if (!channels) {
            _fail(channels.error());
            return;
        }

        m_output = output_state::stopped;
        m_counted = false;
        m_mixer.reset();
        if (*channels != m_source.info.channels) {
            auto mixer =
                media::resampler::make(m_source.info, {.rate = m_source.info.rate, .channels = *channels});
            if (!mixer) {
                m_changed = true;
                _fail(std::move(mixer).error());
                return;
            }

            m_mixer = *std::move(mixer);
        }

        m_channels = channels->count;
        m_ring.assign(static_cast<std::size_t>(m_capacity) * m_channels, 0.0f);
        m_starts.assign(static_cast<std::size_t>(m_capacity), 0);
        _run(m_next.value_or(_furthest({}).sample));
    }

    auto speaker_core::closed() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_output = output_state::closed;
    }

    auto speaker_core::started(const std::expected<void, rei::error>& result) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        if (result) {
            m_output = output_state::started;
            return;
        }

        m_gate.close();
        m_changed = true;
        _fail(result.error());
    }

    auto speaker_core::stopped(media::ticks dropped, detail::speaker_time now) -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_gate.close();
        m_output = output_state::stopped;
        if (m_changed) {
            _stand_at(_furthest({}).sample);
            return;
        }

        auto clock = m_clock.load();
        if (dropped > 0) {
            clock.output = clock.asked - dropped;
            m_next = std::max(clock.during(clock.output).sample, _first_kept());
        } else if (clock.rate != 0) {
            clock.output += m_base.to_ticks(now - clock.due);
        }

        clock.rate = 0;
        m_clock.store(clock);
    }

    auto speaker_core::flushed() -> void {
        const auto lock = std::scoped_lock{m_mutex};
        m_counted = false;
        _run(*m_next);
    }

    auto speaker_core::read() -> void {
        auto lock = std::unique_lock{m_mutex};
        const auto seeks = m_seeks;
        const auto target = m_target;
        lock.unlock();

        const auto sought =
            target ? m_source.seek(m_base.to_duration(*target)) : std::expected<void, rei::error>{};
        const auto taken = sought.and_then(
            [this] -> std::expected<std::size_t, rei::error> { return m_source.read(m_input); });

        lock.lock();
        if (m_seeks != seeks) {
            return;
        }
        if (sought) {
            m_target.reset();
        }
        if (!taken) {
            m_finish = finish{.sample = m_end, .error = taken.error()};
            return;
        }

        const auto channels = std::size_t{m_source.info.channels.count};
        m_kept.append_range(std::span{m_input}.first(*taken));
        m_end += static_cast<media::ticks>(*taken / channels);

        auto places = m_places.load();
        const auto length = m_end - m_round;
        if (places.passages.last().first == m_round) {
            places.passages.last().length = length;
        } else if (length > places.passages.last().length) {
            places.passages.add({.first = m_round, .length = length});
        }

        m_places.store(places);
        if (*taken < m_input.size()) {
            if (m_looped && (length > 0 || places.passages.last().place != 0)) {
                _next_round();
            } else {
                m_finish = finish{.sample = m_end};
            }
        }

        const auto needed = _furthest({}).sample - (m_block * heard_blocks_kept);
        if (const auto passed = needed - _first_kept(); passed >= m_block) {
            m_kept.erase(m_kept.begin(), m_kept.begin() + (passed * static_cast<media::ticks>(channels)));
            m_rounds.erase(m_rounds.begin(), std::ranges::lower_bound(m_rounds, needed));
        }
    }
} // namespace rei::media::detail
