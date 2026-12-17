#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/bits.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/flac.hpp"
#include "rei/media/audio/flac_detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        constexpr auto md5_sines = std::to_array<std::uint32_t>({
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
            0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
            0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
            0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
            0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
            0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
            0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
        });

        constexpr auto md5_rotations = std::to_array<std::array<std::int32_t, 4>>({
            {7, 12, 17, 22},
            {5, 9, 14, 20},
            {4, 11, 16, 23},
            {6, 10, 15, 21},
        });

        constexpr auto most_rate = (std::uint32_t{1} << 20) - 1;
        constexpr auto most_channels = 8U;
        constexpr auto most_residual = (std::int64_t{1} << 31) - 1;
        constexpr auto most_frames = std::uint64_t{1} << 31;
        constexpr auto most_samples = std::uint64_t{1} << 36;
        constexpr auto most_order = 32uz;
        constexpr auto most_partitions = 1uz << 8;
        constexpr auto narrow_parameter = 14U;
        constexpr auto settled_scale = 3.0;
        constexpr auto widest_parameter = 30U;
        constexpr auto encoded_depths = std::to_array<std::uint8_t>({8, 12, 16, 20, 24});
        constexpr auto precision_steps = std::to_array<std::uint32_t>({192, 384, 576, 1'152, 2'304, 4'608});

        enum class stereo_search : std::uint8_t {
            none,
            estimated,
            exhaustive,
        };

        struct preset {
            std::uint32_t block;
            std::uint32_t order;
            std::uint32_t partition_order;
            stereo_search stereo;
            std::uint32_t subdivisions;
        };

        constexpr auto presets = std::to_array<preset>({
            {
                .block = 1'152,
                .order = 0,
                .partition_order = 3,
                .stereo = stereo_search::none,
                .subdivisions = 0,
            },
            {
                .block = 1'152,
                .order = 0,
                .partition_order = 3,
                .stereo = stereo_search::estimated,
                .subdivisions = 0,
            },
            {
                .block = 1'152,
                .order = 0,
                .partition_order = 3,
                .stereo = stereo_search::exhaustive,
                .subdivisions = 0,
            },
            {
                .block = 4'096,
                .order = 6,
                .partition_order = 4,
                .stereo = stereo_search::none,
                .subdivisions = 1,
            },
            {
                .block = 4'096,
                .order = 8,
                .partition_order = 4,
                .stereo = stereo_search::estimated,
                .subdivisions = 1,
            },
            {
                .block = 4'096,
                .order = 8,
                .partition_order = 5,
                .stereo = stereo_search::exhaustive,
                .subdivisions = 1,
            },
            {
                .block = 4'096,
                .order = 8,
                .partition_order = 6,
                .stereo = stereo_search::exhaustive,
                .subdivisions = 2,
            },
            {
                .block = 4'096,
                .order = 12,
                .partition_order = 6,
                .stereo = stereo_search::exhaustive,
                .subdivisions = 2,
            },
            {
                .block = 4'096,
                .order = 12,
                .partition_order = 6,
                .stereo = stereo_search::exhaustive,
                .subdivisions = 3,
            },
        });

        enum class subframe_type : std::uint8_t {
            constant,
            verbatim,
            fixed,
            linear,
        };

        struct rice_plan {
            std::uint32_t partition_order{};
            bool wide{};
            std::array<std::uint8_t, most_partitions> parameters{};
            std::uint64_t bits{};
        };

        struct subframe_plan {
            subframe_type type{subframe_type::verbatim};
            std::uint32_t order{};
            std::uint32_t precision{};
            std::uint32_t shift{};
            std::array<std::int32_t, most_order> coefficients{};
            rice_plan rice{};
            std::uint64_t bits{};
        };

        struct signal {
            std::vector<std::int64_t> values;
            std::vector<std::int64_t> residual;
            std::vector<std::int64_t> trial;
            subframe_plan plan;
            std::uint32_t width{};
            std::uint32_t wasted{};
        };

        struct workbench {
            std::vector<std::vector<double>> windows;
            std::vector<double> energies;
            std::size_t length{};
            std::vector<double> weighted;
            std::vector<std::uint64_t> sums;
        };

        auto folded(std::int64_t value) noexcept -> std::uint64_t {
            return (static_cast<std::uint64_t>(value) << 1) ^ static_cast<std::uint64_t>(value >> 63);
        }

        auto rate_code(std::uint32_t rate) noexcept -> std::uint32_t {
            for (auto code = 1uz; code < detail::flac_rates.size(); code++) {
                if (detail::flac_rates[code] == rate) {
                    return static_cast<std::uint32_t>(code);
                }
            }
            if (rate % 1'000 == 0 && rate / 1'000 <= 0xff) {
                return 12;
            }
            if (rate <= 0xffff) {
                return 13;
            }
            if (rate % 10 == 0 && rate / 10 <= 0xffff) {
                return 14;
            }

            return 0;
        }

        auto block_code(std::size_t length) noexcept -> std::uint32_t {
            if (length == 192) {
                return 1;
            }
            for (auto code = 2U; code <= 5; code++) {
                if (length == 576uz << (code - 2)) {
                    return code;
                }
            }
            for (auto code = 8U; code <= 15; code++) {
                if (length == 256uz << (code - 8)) {
                    return code;
                }
            }

            return length <= 256 ? 6 : 7;
        }

        auto precision_of(std::size_t length, std::uint8_t depth) noexcept -> std::uint32_t {
            const auto steps = std::ranges::count_if(
                precision_steps, [&](std::uint32_t step) -> bool { return length > step; });
            auto precision = 7 + static_cast<std::int32_t>(steps);
            if (depth < 16) {
                precision -= (16 - depth) / 2;
            } else {
                precision += (depth - 16) / 2;
            }

            return static_cast<std::uint32_t>(std::clamp(precision, 5, 15));
        }

        auto taper(std::span<double> window, std::size_t start, std::size_t end, double ramp) -> void {
            const auto edge = std::min(static_cast<double>(end - start) / 2, ramp);
            for (auto i = start; i < end; i++) {
                const auto inside = static_cast<double>(std::min(i - start, end - 1 - i)) + 0.5;
                window[i] = inside < edge ? 0.5 - (0.5 * std::cos(std::numbers::pi * inside / edge)) : 1.0;
            }
        }

        auto shape_windows(workbench& bench, std::size_t length, std::uint32_t subdivisions) -> void {
            bench.length = length;
            bench.windows.clear();
            bench.energies.clear();
            if (subdivisions == 0) {
                return;
            }

            const auto ramp = static_cast<double>(length) / (4.0 * subdivisions);
            const auto add = [&](auto&& shape) -> void {
                auto& window = bench.windows.emplace_back(length, 0.0);
                shape(std::span{window});
                bench.energies.push_back(std::accumulate(
                    window.begin(), window.end(), 0.0,
                    [](double sum, double weight) -> double { return sum + (weight * weight); }));
            };

            add([&](std::span<double> window) -> void {
                taper(window, 0, length, static_cast<double>(length) / 4);
            });
            for (auto parts = 2uz; parts <= subdivisions; parts++) {
                for (auto part = 0uz; part < parts; part++) {
                    add([&](std::span<double> window) -> void {
                        taper(window, part * length / parts, (part + 1) * length / parts, ramp);
                    });
                }
            }
            for (auto parts = 3uz; parts <= subdivisions; parts++) {
                for (auto part = 0uz; part < parts; part++) {
                    add([&](std::span<double> window) -> void {
                        taper(window, 0, part * length / parts, ramp);
                        taper(window, (part + 1) * length / parts, length, ramp);
                    });
                }
            }
        }

        auto parameter_for(std::uint64_t sum, std::size_t count) noexcept
            -> std::pair<std::uint32_t, std::uint64_t> {
            if (count == 0) {
                return {0, 0};
            }

            const auto mean = sum / count;
            const auto guess = mean == 0 ? 0U : static_cast<std::uint32_t>(std::bit_width(mean) - 1);
            auto best = std::pair{0U, std::numeric_limits<std::uint64_t>::max()};
            for (auto parameter = guess == 0 ? 0U : guess - 1;
                 parameter <= std::min(guess + 1, widest_parameter); parameter++) {
                const auto bits = (count * (parameter + 1)) + (sum >> parameter);
                if (bits < best.second) {
                    best = {parameter, bits};
                }
            }

            return best;
        }

        auto plan_rice(std::span<const std::int64_t> residual, std::size_t order, std::uint32_t largest,
                       std::vector<std::uint64_t>& sums) -> rice_plan {
            const auto length = residual.size();
            auto finest = largest;
            while (finest > 0 && (length % (1uz << finest) != 0 || (length >> finest) <= order)) {
                finest--;
            }

            const auto finest_size = length >> finest;
            sums.assign(1uz << finest, 0);
            for (auto part = 0uz; part < sums.size(); part++) {
                for (auto i = std::max(order, part * finest_size); i < (part + 1) * finest_size; i++) {
                    sums[part] += folded(residual[i]);
                }
            }

            auto best = rice_plan{.bits = std::numeric_limits<std::uint64_t>::max()};
            auto trial = rice_plan{};
            for (auto partition_order = finest + 1; partition_order-- > 0;) {
                const auto partitions = 1uz << partition_order;
                const auto size = length >> partition_order;
                auto bits = std::uint64_t{6};
                auto widest = 0U;
                for (auto part = 0uz; part < partitions; part++) {
                    const auto [parameter, cost] = parameter_for(sums[part], size - (part == 0 ? order : 0));
                    trial.parameters[part] = static_cast<std::uint8_t>(parameter);
                    widest = std::max(widest, parameter);
                    bits += cost;
                }

                trial.partition_order = partition_order;
                trial.wide = widest > narrow_parameter;
                trial.bits = bits + (partitions * (trial.wide ? 5 : 4));
                if (trial.bits < best.bits) {
                    best = trial;
                }
                for (auto part = 0uz; part < partitions / 2; part++) {
                    sums[part] = sums[2 * part] + sums[(2 * part) + 1];
                }
            }

            const auto partitions = 1uz << best.partition_order;
            const auto size = length >> best.partition_order;
            best.bits = 6 + (partitions * (best.wide ? 5 : 4));
            for (auto part = 0uz; part < partitions; part++) {
                const auto parameter = best.parameters[part];
                for (auto i = std::max(order, part * size); i < (part + 1) * size; i++) {
                    best.bits += (folded(residual[i]) >> parameter) + 1 + parameter;
                }
            }

            return best;
        }

        auto fixed_residual(std::span<const std::int64_t> values, std::size_t order, std::size_t from,
                            std::span<std::int64_t> into) noexcept -> std::uint64_t {
            auto total = std::uint64_t{};
            for (auto i = from; i < values.size(); i++) {
                auto difference = values[i];
                if (order == 1) {
                    difference -= values[i - 1];
                } else if (order == 2) {
                    difference -= (2 * values[i - 1]) - values[i - 2];
                } else if (order == 3) {
                    difference -= (3 * values[i - 1]) - (3 * values[i - 2]) + values[i - 3];
                } else if (order == 4) {
                    difference -=
                        (4 * values[i - 1]) - (6 * values[i - 2]) + (4 * values[i - 3]) - values[i - 4];
                }
                if (!into.empty()) {
                    into[i] = difference;
                }

                total += static_cast<std::uint64_t>(difference < 0 ? -difference : difference);
            }

            return total;
        }

        auto fixed_totals(std::span<const std::int64_t> values) noexcept -> std::array<std::uint64_t, 5> {
            const auto magnitude = [](std::int64_t value) -> std::uint64_t {
                return static_cast<std::uint64_t>(value < 0 ? -value : value);
            };

            auto totals = std::array<std::uint64_t, 5>{};
            for (auto i = 4uz; i < values.size(); i++) {
                const auto first = values[i] - values[i - 1];
                const auto previous = values[i - 1] - values[i - 2];
                const auto older = values[i - 2] - values[i - 3];
                const auto oldest = values[i - 3] - values[i - 4];
                const auto second = first - previous;
                const auto previous_second = previous - older;
                const auto third = second - previous_second;
                const auto fourth = third - (previous_second - (older - oldest));
                totals[0] += magnitude(values[i]);
                totals[1] += magnitude(first);
                totals[2] += magnitude(second);
                totals[3] += magnitude(third);
                totals[4] += magnitude(fourth);
            }

            return totals;
        }

        auto levinson(std::span<const double> autocorrelation, std::size_t largest,
                      std::array<std::array<double, most_order>, most_order>& coefficients,
                      std::array<double, most_order>& errors) noexcept -> std::size_t {
            auto lpc = std::array<double, most_order>{};
            auto error = autocorrelation[0];
            for (auto order = 0uz; order < largest; order++) {
                auto reflection = autocorrelation[order + 1];
                for (auto j = 0uz; j < order; j++) {
                    reflection -= lpc[j] * autocorrelation[order - j];
                }
                reflection /= error;

                auto next = lpc;
                next[order] = reflection;
                for (auto j = 0uz; j < order; j++) {
                    next[j] = lpc[j] - (reflection * lpc[order - 1 - j]);
                }
                lpc = next;
                error *= 1.0 - (reflection * reflection);
                coefficients[order] = lpc;
                errors[order] = error;
                if (!(error > 0) || !std::isfinite(error)) {
                    return order + 1;
                }
            }

            return largest;
        }

        auto quantize(std::span<const double> lpc, std::uint32_t precision,
                      std::array<std::int32_t, most_order>& into) noexcept -> std::optional<std::uint32_t> {
            const auto largest =
                std::accumulate(lpc.begin(), lpc.end(), 0.0, [](double held, double value) -> double {
                    return std::max(held, std::abs(value));
                });
            if (!(largest > 0) || !std::isfinite(largest)) {
                return std::nullopt;
            }

            auto exponent = 0;
            static_cast<void>(std::frexp(largest, &exponent));
            const auto shift = static_cast<std::int32_t>(precision) - 1 - exponent;
            if (shift < 0) {
                return std::nullopt;
            }

            const auto used = std::min(shift, 15);
            const auto limit = std::int64_t{1} << (precision - 1);
            auto carried = 0.0;
            for (auto j = 0uz; j < lpc.size(); j++) {
                carried += std::ldexp(lpc[j], used);
                const auto rounded = std::clamp<std::int64_t>(std::llround(carried), -limit, limit - 1);
                into[j] = static_cast<std::int32_t>(rounded);
                carried -= static_cast<double>(rounded);
            }

            return static_cast<std::uint32_t>(used);
        }

        auto linear_residual(std::span<const std::int64_t> values, std::span<const std::int32_t> coefficients,
                             std::uint32_t shift, std::span<std::int64_t> into) noexcept -> bool {
            const auto order = coefficients.size();
            for (auto i = order; i < values.size(); i++) {
                auto sum = std::int64_t{};
                for (auto j = 0uz; j < order; j++) {
                    sum += coefficients[j] * values[i - 1 - j];
                }

                const auto difference = values[i] - (sum >> shift);
                if (difference > most_residual || difference < -most_residual) {
                    return false;
                }

                into[i] = difference;
            }

            return true;
        }

        auto adopt(signal& held, const subframe_plan& plan) -> void {
            if (plan.bits < held.plan.bits) {
                held.plan = plan;
                std::swap(held.residual, held.trial);
            }
        }

        auto plan_linear(signal& held, std::uint64_t header, const preset& settings, workbench& bench,
                         std::uint8_t depth) -> void {
            const auto length = held.values.size();
            const auto largest = std::min<std::size_t>(settings.order, length - 1);
            const auto precision = precision_of(length, depth);
            auto autocorrelation = std::array<double, most_order + 1>{};
            auto coefficients = std::array<std::array<double, most_order>, most_order>{};
            auto errors = std::array<double, most_order>{};
            bench.weighted.resize(length);
            for (auto window = 0uz; window < bench.windows.size(); window++) {
                const auto& weights = bench.windows[window];
                for (auto i = 0uz; i < length; i++) {
                    bench.weighted[i] = static_cast<double>(held.values[i]) * weights[i];
                }
                autocorrelation.fill(0.0);
                for (auto i = 0uz; i < length; i++) {
                    const auto current = bench.weighted[i];
                    for (auto lag = 0uz; lag <= std::min(i, largest); lag++) {
                        autocorrelation[lag] += current * bench.weighted[i - lag];
                    }
                }
                if (!(autocorrelation[0] > 0)) {
                    continue;
                }

                const auto found = levinson(autocorrelation, largest, coefficients, errors);
                const auto order_for = [&](double scale) -> std::size_t {
                    auto order = 0uz;
                    auto estimate = std::numeric_limits<double>::max();
                    for (auto candidate = 1uz; candidate <= found; candidate++) {
                        const auto variance = errors[candidate - 1] / (bench.energies[window] * scale);
                        const auto per_sample = variance > 1 ? 0.5 * std::log2(variance) : 0.0;
                        const auto bits = (per_sample * static_cast<double>(length - candidate)) +
                                          static_cast<double>(candidate * (precision + held.width));
                        if (bits < estimate) {
                            estimate = bits;
                            order = candidate;
                        }
                    }

                    return order;
                };

                const auto orders = std::array{order_for(1.0), order_for(settled_scale)};
                for (auto pick = 0uz; pick < orders.size(); pick++) {
                    const auto order = orders[pick];
                    if (order == 0 || (pick > 0 && order == orders[0])) {
                        continue;
                    }

                    auto plan = subframe_plan{
                        .type = subframe_type::linear,
                        .order = static_cast<std::uint32_t>(order),
                        .precision = precision,
                    };
                    const auto shift = quantize(std::span{coefficients[order - 1]}.first(order), precision,
                                                plan.coefficients);
                    if (!shift || !linear_residual(held.values, std::span{plan.coefficients}.first(order),
                                                   *shift, held.trial)) {
                        continue;
                    }

                    plan.shift = *shift;
                    plan.rice = plan_rice(held.trial, order, settings.partition_order, bench.sums);
                    plan.bits = header + (order * held.width) + 4 + 5 + (order * precision) + plan.rice.bits;
                    adopt(held, plan);
                }
            }
        }

        auto plan_signal(signal& held, std::span<const std::int64_t> samples, std::uint32_t width,
                         const preset& settings, workbench& bench, std::uint8_t depth) -> void {
            const auto length = samples.size();
            held.values.assign(samples.begin(), samples.end());
            held.residual.resize(length);
            held.trial.resize(length);
            held.wasted = 0;
            held.width = width;
            if (std::ranges::all_of(samples,
                                    [&](std::int64_t value) -> bool { return value == samples[0]; })) {
                held.plan = subframe_plan{.type = subframe_type::constant, .bits = 8 + width};
                return;
            }

            const auto merged = std::accumulate(samples.begin(), samples.end(), std::uint64_t{},
                                                [](std::uint64_t sum, std::int64_t value) -> std::uint64_t {
                                                    return sum | static_cast<std::uint64_t>(value);
                                                });
            held.wasted = static_cast<std::uint32_t>(std::countr_zero(merged));
            held.width = width - held.wasted;
            for (auto& value : held.values) {
                value >>= held.wasted;
            }

            const auto header = std::uint64_t{8} + held.wasted;
            held.plan =
                subframe_plan{.type = subframe_type::verbatim, .bits = header + (length * held.width)};

            const auto largest = std::min<std::size_t>(4, length - 1);
            auto totals = std::array<std::uint64_t, 5>{};
            if (largest == 4) {
                totals = fixed_totals(held.values);
            } else {
                for (auto candidate = 0uz; candidate <= largest; candidate++) {
                    totals[candidate] = fixed_residual(held.values, candidate, largest, {});
                }
            }

            auto order = 0uz;
            for (auto candidate = 1uz; candidate <= largest; candidate++) {
                if (totals[candidate] < totals[order]) {
                    order = candidate;
                }
            }

            static_cast<void>(fixed_residual(held.values, order, order, held.trial));
            auto plan =
                subframe_plan{.type = subframe_type::fixed, .order = static_cast<std::uint32_t>(order)};
            plan.rice = plan_rice(held.trial, order, settings.partition_order, bench.sums);
            plan.bits = header + (order * held.width) + plan.rice.bits;
            adopt(held, plan);

            if (settings.order > 0 && length > 1) {
                plan_linear(held, header, settings, bench, depth);
            }
        }

        auto write_residual(detail::bit_writer& bits, std::span<const std::int64_t> residual,
                            std::size_t order, const rice_plan& rice) -> void {
            bits.bits(rice.wide ? 1 : 0, 2);
            bits.bits(rice.partition_order, 4);
            const auto partitions = 1uz << rice.partition_order;
            const auto size = residual.size() >> rice.partition_order;
            for (auto part = 0uz; part < partitions; part++) {
                const auto parameter = std::uint32_t{rice.parameters[part]};
                bits.bits(parameter, rice.wide ? 5 : 4);
                const auto low = (std::uint64_t{1} << parameter) - 1;
                for (auto i = std::max(order, part * size); i < (part + 1) * size; i++) {
                    const auto value = folded(residual[i]);
                    const auto quotient = value >> parameter;
                    const auto code =
                        static_cast<std::uint32_t>((std::uint64_t{1} << parameter) | (value & low));
                    if (quotient + parameter + 1 <= 32) {
                        bits.bits(code, static_cast<std::uint32_t>(quotient) + parameter + 1);
                    } else {
                        bits.zeros(static_cast<std::uint32_t>(quotient));
                        bits.bits(code, parameter + 1);
                    }
                }
            }
        }

        auto write_subframe(detail::bit_writer& bits, const signal& held) -> void {
            const auto& plan = held.plan;
            auto type = 1U;
            if (plan.type == subframe_type::constant) {
                type = 0;
            } else if (plan.type == subframe_type::fixed) {
                type = 8 + plan.order;
            } else if (plan.type == subframe_type::linear) {
                type = 31 + plan.order;
            }

            bits.bits((type << 1) | (held.wasted > 0 ? 1U : 0U), 8);
            if (held.wasted > 0) {
                bits.zeros(held.wasted - 1);
                bits.bits(1, 1);
            }

            if (plan.type == subframe_type::constant) {
                bits.bits(static_cast<std::uint32_t>(held.values[0]), held.width);
                return;
            }

            const auto warm_up = plan.type == subframe_type::verbatim ? held.values.size() : plan.order;
            for (auto i = 0uz; i < warm_up; i++) {
                bits.bits(static_cast<std::uint32_t>(held.values[i]), held.width);
            }
            if (plan.type == subframe_type::verbatim) {
                return;
            }

            if (plan.type == subframe_type::linear) {
                bits.bits(plan.precision - 1, 4);
                bits.bits(plan.shift, 5);
                for (auto j = 0uz; j < plan.order; j++) {
                    bits.bits(static_cast<std::uint32_t>(plan.coefficients[j]), plan.precision);
                }
            }

            write_residual(bits, held.residual, plan.order, plan.rice);
        }
    } // namespace

    auto detail::md5::_block(std::span<const std::byte, 64> block) noexcept -> void {
        auto words = std::array<std::uint32_t, 16>{};
        for (auto i = 0uz; i < words.size(); i++) {
            for (auto j = 4uz; j > 0; j--) {
                words[i] = (words[i] << 8) | std::to_integer<std::uint32_t>(block[(i * 4) + j - 1]);
            }
        }

        auto held = m_state;
        for (auto i = 0uz; i < 64; i++) {
            const auto round = i / 16;
            auto mixed = std::uint32_t{};
            auto word = std::size_t{};
            if (round == 0) {
                mixed = (held[1] & held[2]) | (~held[1] & held[3]);
                word = i;
            } else if (round == 1) {
                mixed = (held[3] & held[1]) | (~held[3] & held[2]);
                word = ((5 * i) + 1) % 16;
            } else if (round == 2) {
                mixed = held[1] ^ held[2] ^ held[3];
                word = ((3 * i) + 5) % 16;
            } else {
                mixed = held[2] ^ (held[1] | ~held[3]);
                word = (7 * i) % 16;
            }

            const auto rotated =
                std::rotl(held[0] + mixed + md5_sines[i] + words[word], md5_rotations[round][i % 4]);
            held = {held[3], held[1] + rotated, held[1], held[2]};
        }

        for (auto i = 0uz; i < m_state.size(); i++) {
            m_state[i] += held[i];
        }
    }

    auto detail::md5::update(std::span<const std::byte> bytes) noexcept -> void {
        m_length += bytes.size();
        if (m_held > 0) {
            const auto taken = std::min(bytes.size(), m_pending.size() - m_held);
            std::ranges::copy(bytes.first(taken), m_pending.begin() + static_cast<std::ptrdiff_t>(m_held));
            m_held += taken;
            bytes = bytes.subspan(taken);
            if (m_held < m_pending.size()) {
                return;
            }

            _block(m_pending);
            m_held = 0;
        }
        while (bytes.size() >= 64) {
            _block(bytes.first<64>());
            bytes = bytes.subspan(64);
        }

        std::ranges::copy(bytes, m_pending.begin());
        m_held = bytes.size();
    }

    auto detail::md5::finish() noexcept -> std::array<std::byte, 16> {
        const auto bits = m_length * 8;
        auto tail = std::array<std::byte, 72>{std::byte{0x80}};
        const auto padding = ((m_held < 56 ? 56 : 120) - m_held);
        for (auto i = 0uz; i < 8; i++) {
            tail[padding + i] = static_cast<std::byte>((bits >> (8 * i)) & 0xff);
        }

        update(std::span{tail}.first(padding + 8));
        auto digest = std::array<std::byte, 16>{};
        for (auto i = 0uz; i < digest.size(); i++) {
            digest[i] = static_cast<std::byte>((m_state[i / 4] >> (8 * (i % 4))) & 0xff);
        }

        return digest;
    }

    auto detail::hash_flac_samples(detail::md5& hash, std::span<const std::int64_t> samples,
                                   std::uint32_t block, std::uint32_t channels, std::uint8_t depth,
                                   std::vector<std::byte>& scratch) -> void {
        const auto width = (depth + 7uz) / 8;
        scratch.resize(std::size_t{block} * channels * width);
        auto offset = 0uz;
        for (auto i = 0uz; i < block; i++) {
            for (auto channel = 0uz; channel < channels; channel++) {
                const auto value = static_cast<std::uint64_t>(samples[(channel * block) + i]);
                for (auto byte = 0uz; byte < width; byte++) {
                    scratch[offset] = static_cast<std::byte>((value >> (8 * byte)) & 0xff);
                    offset++;
                }
            }
        }

        hash.update(scratch);
    }

    struct flac::encoder::state {
        preset settings;
        media::audio_stream stream;
        detail::flac_info info;
        std::uint32_t rate_code;
        std::uint32_t depth_code;
        std::uint64_t frames{};
        std::uint64_t samples{};
        bool ended{};
        bool finished{};
        detail::md5 hash{};
        std::vector<std::int64_t> planar{};
        std::vector<std::int64_t> mid{};
        std::vector<std::int64_t> side{};
        std::array<signal, 4> signals{};
        workbench bench{};
        std::vector<std::byte> scratch{};
    };

    flac::encoder::encoder(std::unique_ptr<encoder::state> state) noexcept : m_state(std::move(state)) {}
    flac::encoder::encoder(encoder&& other) noexcept = default;
    auto flac::encoder::operator=(encoder&& other) noexcept -> encoder& = default;
    flac::encoder::~encoder() = default;

    auto flac::encoder::make(const media::sound_info& info, const flac& settings)
        -> std::expected<encoder, rei::error> {
        if (settings.level >= presets.size()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("FLAC has the levels 0 to 8, and {} was asked", settings.level),
            });
        }
        if (!std::ranges::contains(encoded_depths, settings.depth)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("rei encodes FLAC at 8, 12, 16, 20 or 24 bits, and {} was asked", settings.depth),
            });
        }
        if (info.rate == 0 || info.rate > most_rate) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("FLAC holds rates of 1 to {} Hz, and this sound is at {} Hz", most_rate,
                            info.rate),
            });
        }

        const auto channels = info.channels.count;
        if (channels == 0 || channels > most_channels) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("FLAC holds 1 to 8 channels, and this sound has {}", channels),
            });
        }

        const auto named = detail::named_layout(channels);
        if (info.channels != named) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("rei writes FLAC's {} channels as the speakers 0x{:x}, not as 0x{:x}", channels,
                            named.speakers, info.channels.speakers),
            });
        }

        const auto& chosen = presets[settings.level];
        const auto described = detail::flac_info{
            .smallest_block = static_cast<std::uint16_t>(chosen.block),
            .largest_block = static_cast<std::uint16_t>(chosen.block),
            .rate = info.rate,
            .channels = static_cast<std::uint8_t>(channels),
            .depth = settings.depth,
        };
        const auto depth_code =
            std::ranges::find(detail::flac_depths, settings.depth) - detail::flac_depths.begin();
        auto made = std::make_unique<encoder::state>(encoder::state{
            .settings = chosen,
            .stream =
                media::audio_stream{
                    .codec = std::string{flac::name()},
                    .config = detail::write_flac_info(described),
                    .sound = info,
                    .depth = settings.depth,
                    .time_base = {.numerator = 1, .denominator = info.rate},
                },
            .info = described,
            .rate_code = rate_code(info.rate),
            .depth_code = static_cast<std::uint32_t>(depth_code),
        });

        return encoder{std::move(made)};
    }

    auto flac::encoder::stream() const noexcept -> const media::audio_stream& {
        return m_state->stream;
    }

    auto flac::encoder::block() const noexcept -> media::ticks {
        return m_state->settings.block;
    }

    auto flac::encoder::encode(std::span<const float> block, std::vector<std::byte>& into)
        -> std::expected<void, rei::error> {
        auto& state = *m_state;
        into.clear();

        const auto channels = std::size_t{state.info.channels};
        const auto length = block.size() / channels;
        if (state.finished) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "the FLAC encoder has finished",
            });
        }
        if (block.size() % channels != 0 || length == 0 || length > state.settings.block) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a FLAC block holds 1 to {} samples of {} channels, and {} values came",
                            state.settings.block, channels, block.size()),
            });
        }
        if (state.ended) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                "a FLAC block came after a shorter one, which had to be the last",
            });
        }
        if (state.frames >= most_frames) {
            return std::unexpected(rei::error{
                media::error_code::limit_exceeded,
                std::format("a FLAC stream holds {} frames of fixed length", most_frames),
            });
        }

        const auto depth = state.info.depth;
        const auto scale = std::ldexp(1.0, depth - 1);
        state.planar.resize(channels * length);
        for (auto i = 0uz; i < length; i++) {
            for (auto channel = 0uz; channel < channels; channel++) {
                const auto value = static_cast<double>(block[(i * channels) + channel]);
                const auto rounded =
                    std::isnan(value) ? 0.0 : std::clamp(std::round(value * scale), -scale, scale - 1);
                state.planar[(channel * length) + i] = static_cast<std::int64_t>(rounded);
            }
        }
        detail::hash_flac_samples(state.hash, state.planar, static_cast<std::uint32_t>(length),
                                  static_cast<std::uint32_t>(channels), depth, state.scratch);

        const auto& settings = state.settings;
        if (state.bench.length != length) {
            shape_windows(state.bench, length, settings.subdivisions);
        }

        const auto plan = [&](signal& held, std::span<const std::int64_t> samples,
                              std::uint32_t width) -> void {
            plan_signal(held, samples, width, settings, state.bench, depth);
        };
        const auto channel = [&](std::size_t index) -> std::span<const std::int64_t> {
            return std::span{state.planar}.subspan(index * length, length);
        };

        auto assignment = static_cast<std::uint32_t>(channels - 1);
        auto chosen = std::pair{0uz, 1uz};
        const auto paired = channels == 2 && settings.stereo != stereo_search::none;
        if (paired) {
            state.mid.resize(length);
            state.side.resize(length);
            for (auto i = 0uz; i < length; i++) {
                state.mid[i] = (channel(0)[i] + channel(1)[i]) >> 1;
                state.side[i] = channel(0)[i] - channel(1)[i];
            }

            const auto sources = std::array{
                channel(0),
                channel(1),
                std::span<const std::int64_t>{state.side},
                std::span<const std::int64_t>{state.mid},
            };
            const auto widths = std::to_array<std::uint32_t>({depth, depth, depth + 1U, depth});
            auto costs = std::array<std::uint64_t, 4>{};
            for (auto index = 0uz; index < sources.size(); index++) {
                if (settings.stereo == stereo_search::exhaustive) {
                    plan(state.signals[index], sources[index], widths[index]);
                    costs[index] = state.signals[index].plan.bits;
                } else {
                    costs[index] = fixed_residual(sources[index], std::min(2uz, length - 1),
                                                  std::min(2uz, length - 1), {});
                }
            }

            const auto pairs =
                std::to_array<std::pair<std::size_t, std::size_t>>({{0, 1}, {0, 2}, {2, 1}, {3, 2}});
            auto best = 0uz;
            for (auto candidate = 1uz; candidate < pairs.size(); candidate++) {
                const auto [first, second] = pairs[candidate];
                if (costs[first] + costs[second] < costs[pairs[best].first] + costs[pairs[best].second]) {
                    best = candidate;
                }
            }

            chosen = pairs[best];
            assignment = best == 0 ? 1U : static_cast<std::uint32_t>(7 + best);
            if (settings.stereo == stereo_search::estimated) {
                plan(state.signals[chosen.first], sources[chosen.first], widths[chosen.first]);
                plan(state.signals[chosen.second], sources[chosen.second], widths[chosen.second]);
            }
        }

        const auto code = block_code(length);
        into.push_back(std::byte{0xff});
        into.push_back(std::byte{0xf8});
        into.push_back(static_cast<std::byte>((code << 4) | state.rate_code));
        into.push_back(static_cast<std::byte>((assignment << 4) | (state.depth_code << 1)));
        detail::write_flac_number(state.frames, into);
        if (code == 6) {
            into.push_back(static_cast<std::byte>(length - 1));
        } else if (code == 7) {
            into.push_back(static_cast<std::byte>((length - 1) >> 8));
            into.push_back(static_cast<std::byte>((length - 1) & 0xff));
        }

        const auto rate = state.info.rate;
        if (state.rate_code == 12) {
            into.push_back(static_cast<std::byte>(rate / 1'000));
        } else if (state.rate_code == 13 || state.rate_code == 14) {
            const auto coded = state.rate_code == 13 ? rate : rate / 10;
            into.push_back(static_cast<std::byte>(coded >> 8));
            into.push_back(static_cast<std::byte>(coded & 0xff));
        }
        into.push_back(static_cast<std::byte>(detail::flac_crc8(into)));

        auto bits = detail::bit_writer{into};
        if (paired) {
            write_subframe(bits, state.signals[chosen.first]);
            write_subframe(bits, state.signals[chosen.second]);
        } else {
            for (auto index = 0uz; index < channels; index++) {
                plan(state.signals[0], channel(index), depth);
                write_subframe(bits, state.signals[0]);
            }
        }
        bits.align();

        const auto crc = detail::flac_crc16(into);
        into.push_back(static_cast<std::byte>(crc >> 8));
        into.push_back(static_cast<std::byte>(crc & 0xff));

        const auto size = static_cast<std::uint32_t>(into.size());
        state.info.smallest_frame = state.frames == 0 ? size : std::min(state.info.smallest_frame, size);
        state.info.largest_frame = std::max(state.info.largest_frame, size);
        state.frames++;
        state.samples += length;
        state.ended = length < settings.block;
        return {};
    }

    auto flac::encoder::finish() -> void {
        auto& state = *m_state;
        if (state.finished) {
            return;
        }

        state.finished = true;
        state.info.samples = state.samples < most_samples ? state.samples : 0;
        state.info.md5 = state.hash.finish();
        state.stream.config = detail::write_flac_info(state.info);
        state.stream.duration = static_cast<media::ticks>(state.samples);
    }
} // namespace rei::media
