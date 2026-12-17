#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

#include "rei/media/audio/aac_transform.hpp"

namespace rei::media::detail {
    namespace {
        using complex = std::complex<float>;

        constexpr auto window_lengths = std::to_array<std::size_t>({1'024, 128, 960, 120});

        using window_set = std::array<std::vector<float>, 2 * window_lengths.size()>;

        auto multiply(complex left, complex right) noexcept -> complex {
            return {(left.real() * right.real()) - (left.imag() * right.imag()),
                    (left.real() * right.imag()) + (left.imag() * right.real())};
        }

        auto turn(double fraction) -> complex {
            const auto angle = -2.0 * std::numbers::pi * fraction;
            return {static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle))};
        }

        auto radix_of(std::size_t length) noexcept -> std::size_t {
            for (const auto radix : {4uz, 2uz, 3uz}) {
                if (length % radix == 0) {
                    return radix;
                }
            }

            return 5;
        }

        auto bessel(double value) -> double {
            auto sum = 1.0;
            auto term = 1.0;
            for (auto k = 1; k < 200 && term > sum * 1e-17; k++) {
                const auto factor = value / (2.0 * k);
                term *= factor * factor;
                sum += term;
            }

            return sum;
        }

        auto sine_window(std::size_t length) -> std::vector<float> {
            auto window = std::vector<float>(length);
            for (auto index = 0uz; index < length; index++) {
                window[index] =
                    static_cast<float>(std::sin(std::numbers::pi * (static_cast<double>(index) + 0.5) /
                                                (2.0 * static_cast<double>(length))));
            }

            return window;
        }

        auto kbd_window(std::size_t length, double alpha) -> std::vector<float> {
            const auto quarter = static_cast<double>(length) / 2.0;
            auto kernel = std::vector<double>(length + 1);
            for (auto index = 0uz; index <= length; index++) {
                const auto position = (static_cast<double>(index) - quarter) / quarter;
                kernel[index] =
                    bessel(std::numbers::pi * alpha * std::sqrt(std::max(0.0, 1.0 - (position * position))));
            }

            auto total = 0.0;
            for (const auto value : kernel) {
                total += value;
            }

            auto window = std::vector<float>(length);
            auto running = 0.0;
            for (auto index = 0uz; index < length; index++) {
                running += kernel[index];
                window[index] = static_cast<float>(std::sqrt(running / total));
            }

            return window;
        }
    } // namespace

    aac_fft::aac_fft(std::size_t size) : m_size(size) {
        auto remaining = size;
        while (remaining > 1) {
            const auto radix = radix_of(remaining);
            const auto count = remaining / radix;
            m_stages.push_back({.radix = radix, .length = remaining, .twiddles = m_twiddles.size()});
            for (auto group = 0uz; group < count; group++) {
                for (auto branch = 1uz; branch < radix; branch++) {
                    m_twiddles.push_back(
                        turn(static_cast<double>(group * branch) / static_cast<double>(remaining)));
                }
            }
            for (auto k = 0uz; k < radix; k++) {
                m_twiddles.push_back(turn(static_cast<double>(k) / static_cast<double>(radix)));
            }

            remaining = count;
        }
    }

    auto aac_fft::transform(std::span<complex> data, std::span<complex> scratch) const -> void {
        auto from = data;
        auto into = scratch;
        auto stride = 1uz;
        for (const auto& stage : m_stages) {
            const auto count = stage.length / stage.radix;
            const auto twiddles = std::span{m_twiddles}.subspan(stage.twiddles);
            if (stage.radix == 4) {
                for (auto group = 0uz; group < count; group++) {
                    const auto first = twiddles[3 * group];
                    const auto second = twiddles[(3 * group) + 1];
                    const auto third = twiddles[(3 * group) + 2];
                    for (auto offset = 0uz; offset < stride; offset++) {
                        const auto in0 = from[offset + (stride * group)];
                        const auto in1 = from[offset + (stride * (group + count))];
                        const auto in2 = from[offset + (stride * (group + (2 * count)))];
                        const auto in3 = from[offset + (stride * (group + (3 * count)))];
                        const auto sum = in0 + in2;
                        const auto difference = in0 - in2;
                        const auto odd_sum = in1 + in3;
                        const auto odd_difference = in1 - in3;
                        const auto rotated = complex{odd_difference.imag(), -odd_difference.real()};
                        into[offset + (stride * (4 * group))] = sum + odd_sum;
                        into[offset + (stride * ((4 * group) + 1))] = multiply(difference + rotated, first);
                        into[offset + (stride * ((4 * group) + 2))] = multiply(sum - odd_sum, second);
                        into[offset + (stride * ((4 * group) + 3))] = multiply(difference - rotated, third);
                    }
                }
            } else if (stage.radix == 2) {
                for (auto group = 0uz; group < count; group++) {
                    const auto twiddle = twiddles[group];
                    for (auto offset = 0uz; offset < stride; offset++) {
                        const auto in0 = from[offset + (stride * group)];
                        const auto in1 = from[offset + (stride * (group + count))];
                        into[offset + (stride * (2 * group))] = in0 + in1;
                        into[offset + (stride * ((2 * group) + 1))] = multiply(in0 - in1, twiddle);
                    }
                }
            } else {
                const auto radix = stage.radix;
                const auto roots = twiddles.subspan(count * (radix - 1), radix);
                auto inputs = std::array<complex, 5>{};
                for (auto group = 0uz; group < count; group++) {
                    for (auto offset = 0uz; offset < stride; offset++) {
                        for (auto j = 0uz; j < radix; j++) {
                            inputs[j] = from[offset + (stride * (group + (j * count)))];
                        }
                        for (auto output = 0uz; output < radix; output++) {
                            auto sum = inputs[0];
                            for (auto j = 1uz; j < radix; j++) {
                                sum += multiply(inputs[j], roots[(j * output) % radix]);
                            }

                            into[offset + (stride * ((radix * group) + output))] =
                                output == 0 ? sum
                                            : multiply(sum, twiddles[(group * (radix - 1)) + output - 1]);
                        }
                    }
                }
            }

            std::swap(from, into);
            stride *= stage.radix;
        }
        if (from.data() != data.data()) {
            std::ranges::copy(from.first(m_size), data.begin());
        }
    }

    aac_mdct::aac_mdct(std::size_t length, double scale)
        : m_length(length), m_fft(length / 2), m_before(length / 2), m_after(length / 2), m_data(length / 2),
          m_scratch(length / 2), m_folded(length) {
        const auto eighths = 8.0 * static_cast<double>(length);
        for (auto k = 0uz; k < length / 2; k++) {
            m_before[k] = turn(static_cast<double>((4 * k) + 1) / eighths);
            m_after[k] = turn(static_cast<double>(4 * k) / eighths) * static_cast<float>(scale);
        }
    }

    auto aac_mdct::_dct_iv(std::span<const float> input, std::span<float> output) -> void {
        const auto half = m_length / 2;
        for (auto k = 0uz; k < half; k++) {
            m_data[k] = multiply({input[2 * k], input[m_length - 1 - (2 * k)]}, m_before[k]);
        }

        m_fft.transform(m_data, m_scratch);

        for (auto index = 0uz; index < half; index++) {
            const auto value = multiply(m_data[index], m_after[index]);
            output[2 * index] = value.real();
            output[m_length - 1 - (2 * index)] = -value.imag();
        }
    }

    auto aac_mdct::inverse(std::span<const float> coefficients, std::span<float> samples) -> void {
        _dct_iv(coefficients, m_folded);

        const auto half = m_length / 2;
        for (auto index = 0uz; index < half; index++) {
            samples[index] = m_folded[index + half];
            samples[index + half] = -m_folded[m_length - 1 - index];
            samples[index + m_length] = -m_folded[half - 1 - index];
            samples[index + m_length + half] = -m_folded[index];
        }
    }

    auto aac_mdct::forward(std::span<const float> samples, std::span<float> coefficients) -> void {
        const auto half = m_length / 2;
        for (auto index = 0uz; index < half; index++) {
            m_folded[index] = -samples[m_length + half - 1 - index] - samples[index + m_length + half];
            m_folded[index + half] = samples[index] - samples[m_length - 1 - index];
        }

        _dct_iv(m_folded, coefficients);
    }

    auto aac_window(std::size_t length, std::uint8_t shape) -> std::span<const float> {
        static const auto windows = [] -> window_set {
            auto made = window_set{};
            for (auto i = 0uz; i < window_lengths.size(); i++) {
                made[2 * i] = sine_window(window_lengths[i]);
                made[(2 * i) + 1] = kbd_window(window_lengths[i], window_lengths[i] >= 960 ? 4.0 : 6.0);
            }

            return made;
        }();

        const auto index =
            static_cast<std::size_t>(std::ranges::find(window_lengths, length) - window_lengths.begin());
        return windows[(2 * index) + (shape != 0 ? 1 : 0)];
    }
} // namespace rei::media::detail
