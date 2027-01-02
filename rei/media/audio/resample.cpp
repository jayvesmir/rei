#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <numbers>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/resample.hpp"
#include "rei/media/detail/targets.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "rei/media/audio/resample.cpp"
#include "hwy/foreach_target.h"

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();

namespace rei::media::HWY_NAMESPACE {
    namespace {
        namespace portable = hwy::HWY_NAMESPACE;

        using floats = portable::ScalableTag<float>;

        HWY_ATTR auto dot(std::span<const float> weights, std::span<const float> values) -> float {
            const auto tag = floats{};
            const auto lanes = portable::Lanes(tag);
            auto first = portable::Zero(tag);
            auto second = portable::Zero(tag);
            auto index = 0uz;
            while (index + (2 * lanes) <= weights.size()) {
                first = portable::MulAdd(portable::LoadU(tag, weights.data() + index),
                                         portable::LoadU(tag, values.data() + index), first);
                second = portable::MulAdd(portable::LoadU(tag, weights.data() + index + lanes),
                                          portable::LoadU(tag, values.data() + index + lanes), second);
                index += 2 * lanes;
            }

            if (index + lanes <= weights.size()) {
                first = portable::MulAdd(portable::LoadU(tag, weights.data() + index),
                                         portable::LoadU(tag, values.data() + index), first);
                index += lanes;
            }

            auto sum = portable::ReduceSum(tag, portable::Add(first, second));
            while (index < weights.size()) {
                sum += weights[index] * values[index];
                index++;
            }

            return sum;
        }
    } // namespace
} // namespace rei::media::HWY_NAMESPACE

HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace rei::media {
    namespace {
        HWY_EXPORT(dot);

        constexpr auto lowest_rate = std::uint32_t{8'000};
        constexpr auto highest_rate = std::uint32_t{384'000};
        constexpr auto passband = 0.91;
        constexpr auto attenuation = 120.0;
        constexpr auto largest_table = std::uint64_t{1} << 20;
        constexpr auto kernel_density = 4'096.0;
        constexpr auto deepest_route = 4;

        constexpr auto half_power = std::numbers::sqrt2_v<float> / 2;

        struct route {
            std::uint32_t position;
            float gain;
        };

        auto routes(std::uint32_t position, std::uint32_t outputs, bool mono) -> std::vector<route> {
            const auto has = [&](std::uint32_t wanted) -> bool { return (outputs & wanted) == wanted; };

            switch (position) {
            case channel::front_left:
            case channel::front_right:
                return {{.position = channel::front_center, .gain = 0.5f}};
            case channel::front_center: {
                const auto gain = mono ? 1.0f : half_power;
                return {
                    {.position = channel::front_left, .gain = gain},
                    {.position = channel::front_right, .gain = gain},
                };
            }
            case channel::back_left:
                return has(channel::side_left)
                           ? std::vector<route>{{.position = channel::side_left, .gain = 1.0f}}
                           : std::vector<route>{{.position = channel::front_left, .gain = half_power}};
            case channel::back_right:
                return has(channel::side_right)
                           ? std::vector<route>{{.position = channel::side_right, .gain = 1.0f}}
                           : std::vector<route>{{.position = channel::front_right, .gain = half_power}};
            case channel::side_left:
                return has(channel::back_left)
                           ? std::vector<route>{{.position = channel::back_left, .gain = 1.0f}}
                           : std::vector<route>{{.position = channel::front_left, .gain = half_power}};
            case channel::side_right:
                return has(channel::back_right)
                           ? std::vector<route>{{.position = channel::back_right, .gain = 1.0f}}
                           : std::vector<route>{{.position = channel::front_right, .gain = half_power}};
            case channel::front_left_of_center:
                if (has(channel::front_left | channel::front_center)) {
                    return {
                        {.position = channel::front_left, .gain = half_power},
                        {.position = channel::front_center, .gain = half_power},
                    };
                }

                return {{.position = channel::front_left, .gain = 1.0f}};
            case channel::front_right_of_center:
                if (has(channel::front_right | channel::front_center)) {
                    return {
                        {.position = channel::front_right, .gain = half_power},
                        {.position = channel::front_center, .gain = half_power},
                    };
                }

                return {{.position = channel::front_right, .gain = 1.0f}};
            case channel::back_center:
                if (has(channel::back_left | channel::back_right)) {
                    return {
                        {.position = channel::back_left, .gain = half_power},
                        {.position = channel::back_right, .gain = half_power},
                    };
                }
                if (has(channel::side_left | channel::side_right)) {
                    return {
                        {.position = channel::side_left, .gain = half_power},
                        {.position = channel::side_right, .gain = half_power},
                    };
                }

                return {
                    {.position = channel::front_left, .gain = 0.5f},
                    {.position = channel::front_right, .gain = 0.5f},
                };
            case channel::low_frequency:
                return {};
            case channel::top_center:
            case channel::top_front_center:
                return {
                    {.position = channel::front_center, .gain = half_power},
                };
            case channel::top_front_left:
                return {{.position = channel::front_left, .gain = half_power}};
            case channel::top_front_right:
                return {{.position = channel::front_right, .gain = half_power}};
            case channel::top_back_left:
                return {{.position = channel::back_left, .gain = half_power}};
            case channel::top_back_center:
                return {{.position = channel::back_center, .gain = half_power}};
            case channel::top_back_right:
                return {
                    {.position = channel::back_right, .gain = half_power},
                };
            default:
                return {};
            }
        }

        auto place(std::vector<float>& mix, const media::channel_layout& from,
                   const media::channel_layout& into, std::size_t input, std::uint32_t position, float gain,
                   std::int32_t depth) -> void {
            if ((into.speakers & position) != 0) {
                const auto output = static_cast<std::size_t>(std::popcount(into.speakers & (position - 1)));
                mix[(output * from.count) + input] += gain;
                return;
            }
            if (depth == deepest_route) {
                return;
            }

            for (const auto& next : routes(position, into.speakers, from == media::mono)) {
                place(mix, from, into, input, next.position, gain * next.gain, depth + 1);
            }
        }

        auto mix_of(const media::channel_layout& from, const media::channel_layout& into)
            -> std::vector<float> {
            auto mix = std::vector<float>(std::size_t{from.count} * into.count);
            auto input = 0uz;
            for (auto position = std::uint32_t{1}; position != 0; position <<= 1) {
                if ((from.speakers & position) != 0) {
                    place(mix, from, into, input, position, 1.0f, 0);
                    input++;
                }
            }

            return mix;
        }

        auto bessel(double value) noexcept -> double {
            const auto half = value / 2;
            auto sum = 1.0;
            auto term = 1.0;
            for (auto k = 1; term > sum * 1e-17; k++) {
                term *= (half / k) * (half / k);
                sum += term;
            }

            return sum;
        }

        auto normalize(std::span<float> row) noexcept -> void {
            const auto sum = std::accumulate(row.begin(), row.end(), 0.0);
            for (auto& weight : row) {
                weight = static_cast<float>(weight / sum);
            }
        }
    } // namespace

    resampler::resampler(const media::sound_info& from, const media::sound_info& into) noexcept
        : m_from(from), m_into(into) {}

    auto resampler::make(const media::sound_info& from, const media::sound_info& into)
        -> std::expected<media::resampler, rei::error> {
        for (const auto& info : {from, into}) {
            if (info.rate == 0 || info.channels.count == 0 ||
                (info.channels.speakers != 0 &&
                 std::popcount(info.channels.speakers) != static_cast<std::int32_t>(info.channels.count))) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_argument,
                    std::format("{} channels (speakers 0x{:x}) at {} Hz isn't a sound", info.channels.count,
                                info.channels.speakers, info.rate),
                });
            }
        }
        if (from.rate != into.rate &&
            (std::min(from.rate, into.rate) < lowest_rate || std::max(from.rate, into.rate) > highest_rate)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei converts rates from {} to {} Hz, not {} Hz to {} Hz", lowest_rate,
                            highest_rate, from.rate, into.rate),
            });
        }

        const auto unnamed = from.channels.speakers == 0 || into.channels.speakers == 0;
        if (unnamed && from.channels.count != into.channels.count) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("{} channels without speakers can't be mixed into {} channels",
                            from.channels.count, into.channels.count),
            });
        }

        auto made = media::resampler{from, into};
        if (!unnamed && from.channels != into.channels) {
            made.m_mix = mix_of(from.channels, into.channels);
        }
        if (from.rate != into.rate) {
            const auto common = std::gcd(from.rate, into.rate);
            made.m_up = into.rate / common;
            made.m_down = from.rate / common;
            made._design();
        }

        made.reset();
        return made;
    }

    auto resampler::_resamples() const noexcept -> bool {
        return m_from.rate != m_into.rate;
    }

    auto resampler::_design() -> void {
        const auto nyquist = std::min(m_from.rate, m_into.rate) / 2.0;
        const auto cutoff = nyquist * (1 + passband) / 2 / m_from.rate;
        const auto transition = nyquist * (1 - passband) / m_from.rate;
        const auto width = (attenuation - 7.95) / (2.285 * 2 * std::numbers::pi * transition) / 2;
        const auto shape = 0.1102 * (attenuation - 8.7);
        m_reach = static_cast<std::int64_t>(std::ceil(width));

        const auto kernel = [&](double offset) -> double {
            const auto distance = std::abs(offset);
            if (distance >= width) {
                return 0;
            }

            const auto angle = 2 * std::numbers::pi * cutoff * offset;
            const auto sinc = distance < 1e-12 ? 2 * cutoff : std::sin(angle) / (std::numbers::pi * offset);
            const auto ratio = distance / width;
            return sinc * bessel(shape * std::sqrt(1 - (ratio * ratio))) / bessel(shape);
        };

        const auto taps = static_cast<std::size_t>(2 * m_reach);
        m_row.resize(taps);
        if (m_up * taps <= largest_table) {
            m_rows.resize(m_up * taps);
            for (auto phase = std::uint64_t{}; phase < m_up; phase++) {
                const auto row = std::span{m_rows}.subspan(phase * taps, taps);
                const auto fraction = static_cast<double>(phase) / static_cast<double>(m_up);
                for (auto i = 0uz; i < taps; i++) {
                    row[i] = static_cast<float>(
                        kernel(fraction + static_cast<double>(m_reach - 1) - static_cast<double>(i)));
                }

                normalize(row);
            }

            return;
        }

        m_density = std::ceil(kernel_density * 2 * cutoff);
        m_kernel.resize(static_cast<std::size_t>(std::ceil(width * m_density)) + 2);
        for (auto i = 0uz; i < m_kernel.size(); i++) {
            m_kernel[i] = static_cast<float>(kernel(static_cast<double>(i) / m_density));
        }
    }

    auto resampler::_mix(std::span<const float> input) -> std::span<const float> {
        if (m_mix.empty()) {
            return input;
        }

        const auto inputs = std::size_t{m_from.channels.count};
        const auto outputs = std::size_t{m_into.channels.count};
        const auto count = input.size() / inputs;
        m_mixed.resize(count * outputs);
        for (auto i = 0uz; i < count; i++) {
            const auto sample = input.subspan(i * inputs, inputs);
            for (auto output = 0uz; output < outputs; output++) {
                const auto weights = std::span{m_mix}.subspan(output * inputs, inputs);
                m_mixed[(i * outputs) + output] =
                    std::inner_product(weights.begin(), weights.end(), sample.begin(), 0.0f);
            }
        }

        return m_mixed;
    }

    auto resampler::_hold(std::span<const float> input, std::size_t zeros) -> void {
        const auto channels = m_history.size();
        const auto count = input.size() / channels;
        for (auto channel = 0uz; channel < channels; channel++) {
            auto& history = m_history[channel];
            history.reserve(history.size() + count + zeros);
            for (auto i = 0uz; i < count; i++) {
                history.push_back(input[(i * channels) + channel]);
            }

            history.resize(history.size() + zeros);
        }
    }

    auto resampler::_row(std::uint64_t phase) -> std::span<const float> {
        const auto taps = m_row.size();
        if (!m_rows.empty()) {
            return std::span{m_rows}.subspan(phase * taps, taps);
        }

        const auto fraction = static_cast<double>(phase) / static_cast<double>(m_up);
        for (auto i = 0uz; i < taps; i++) {
            const auto offset =
                std::abs(fraction + static_cast<double>(m_reach - 1) - static_cast<double>(i));
            const auto position = offset * m_density;
            const auto index = static_cast<std::size_t>(position);
            if (index + 1 >= m_kernel.size()) {
                m_row[i] = 0;
                continue;
            }

            const auto weight = position - static_cast<double>(index);
            m_row[i] =
                static_cast<float>(m_kernel[index] + ((m_kernel[index + 1] - m_kernel[index]) * weight));
        }

        normalize(m_row);
        return m_row;
    }

    auto resampler::_produce(std::int64_t last, std::vector<float>& into) -> void {
        const auto channels = m_history.size();
        const auto taps = m_row.size();
        const auto held = static_cast<std::int64_t>(m_history.front().size());
        const auto step = static_cast<std::int64_t>(m_down / m_up);
        const auto remainder = m_down % m_up;
        while (m_produced < last && m_index + m_reach < m_first + held) {
            const auto row = _row(m_phase);
            const auto offset = static_cast<std::size_t>(m_index - m_reach + 1 - m_first);
            for (auto channel = 0uz; channel < channels; channel++) {
                into.push_back(
                    HWY_DYNAMIC_DISPATCH(dot)(row, std::span{m_history[channel]}.subspan(offset, taps)));
            }

            m_index += step;
            m_phase += remainder;
            if (m_phase >= m_up) {
                m_phase -= m_up;
                m_index++;
            }

            m_produced++;
        }

        const auto unused = std::clamp<std::int64_t>(m_index - m_reach + 1 - m_first, 0, held);
        for (auto& history : m_history) {
            history.erase(history.begin(), history.begin() + unused);
        }

        m_first += unused;
    }

    auto resampler::from() const noexcept -> const media::sound_info& {
        return m_from;
    }

    auto resampler::into() const noexcept -> const media::sound_info& {
        return m_into;
    }

    auto resampler::start_before(media::ticks output) const noexcept -> resampler::start {
        if (!_resamples()) {
            return {.input = output, .output = output};
        }

        const auto outputs = static_cast<media::ticks>(m_up);
        const auto inputs = static_cast<media::ticks>(m_down);
        const auto periods = std::max<media::ticks>(output, 0) / outputs;
        const auto back = (m_reach + inputs - 1) / inputs;
        const auto first = std::max<media::ticks>(periods - back, 0);
        return {.input = first * inputs, .output = first * outputs};
    }

    auto resampler::convert(std::span<const float> input, std::vector<float>& into)
        -> std::expected<void, rei::error> {
        into.clear();
        if (input.size() % m_from.channels.count != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("{} floats aren't whole samples of {} channels", input.size(),
                            m_from.channels.count),
            });
        }

        const auto mixed = _mix(input);
        if (!_resamples()) {
            into.assign(mixed.begin(), mixed.end());
            return {};
        }

        _hold(mixed, 0);
        m_received += static_cast<std::int64_t>(input.size() / m_from.channels.count);
        _produce(std::numeric_limits<std::int64_t>::max(), into);
        return {};
    }

    auto resampler::flush(std::vector<float>& into) -> void {
        into.clear();
        if (!_resamples()) {
            return;
        }

        const auto last = detail::scale(m_received, m_up, m_down, detail::rounding::nearest);
        _hold({}, static_cast<std::size_t>(m_reach) + 1);
        _produce(last, into);
        reset();
    }

    auto resampler::reset() -> void {
        m_history.resize(m_into.channels.count);
        for (auto& history : m_history) {
            history.assign(static_cast<std::size_t>(std::max<std::int64_t>(m_reach - 1, 0)), 0.0f);
        }

        m_first = -std::max<std::int64_t>(m_reach - 1, 0);
        m_received = 0;
        m_index = 0;
        m_phase = 0;
        m_produced = 0;
    }
} // namespace rei::media
#endif
