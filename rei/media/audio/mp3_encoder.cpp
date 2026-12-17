#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/bits.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/mp3.hpp"
#include "rei/media/audio/mp3_detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        namespace layer3 = detail::layer3;

        constexpr auto lines = layer3::granule_lines;
        constexpr auto subbands = layer3::subbands;
        constexpr auto slots = layer3::subband_lines;
        constexpr auto short_lines = lines / 3;
        constexpr auto encoder_priming = media::ticks{1'633};
        constexpr auto largest_value = 8'206;
        constexpr auto most_granule_bits = 4'095;
        constexpr auto attack_offset = 128uz;
        constexpr auto entropy_floor = 100.0;
        constexpr auto short_weight = 2.0;
        constexpr auto quantizer_bias = 0.4054F;
        constexpr auto segment_length = 144uz;
        constexpr auto segments = 4uz;
        constexpr auto attack_ratio = 10.0F;
        constexpr auto quiet_segment = 1e-5F;
        constexpr auto most_iterations = 24;
        constexpr auto most_bands = 3 * layer3::short_band_count;
        constexpr auto full_scale_level = 96.0;
        constexpr auto stereo_bitrates = std::to_array<std::uint32_t>({192'000, 96'000, 48'000});

        using spectrum = std::array<float, lines>;
        using quantized = std::array<std::int32_t, lines>;
        using subband_block = std::array<std::array<float, slots>, subbands>;

        struct band {
            std::uint16_t start;
            std::uint16_t end;
            std::uint8_t scalefactor;
            std::uint8_t window;
        };

        struct partition {
            std::uint16_t start;
            std::uint16_t end;
            std::uint8_t band;
            float bark;
            float ath;
        };

        struct layout {
            std::vector<band> bands;
            std::vector<partition> partitions;
            std::vector<float> spreading;
        };

        struct encoder_tables {
            std::array<float, 512> window;
            std::array<std::array<float, 64>, subbands> matrix;
            std::array<std::array<float, 36>, slots> long_cosines;
            std::array<std::array<float, 12>, 6> short_cosines;
            std::array<std::array<std::uint8_t, 256>, 32> pair_lengths;
            std::array<std::array<std::uint8_t, 16>, 2> quad_lengths;
            std::array<float, largest_value + 1> powers;
        };

        auto make_encoder_tables() -> encoder_tables {
            auto made = encoder_tables{};
            const auto& shapes = layer3::transforms();
            for (auto i = 0uz; i < made.window.size(); i++) {
                made.window[i] = shapes.synthesis_window[i] / 32.0F;
            }
            for (auto k = 0uz; k < subbands; k++) {
                for (auto i = 0uz; i < 64; i++) {
                    made.matrix[k][i] =
                        static_cast<float>(std::cos(((2.0 * static_cast<double>(k)) + 1) *
                                                    (static_cast<double>(i) - 16) * std::numbers::pi / 64));
                }
            }
            for (auto k = 0uz; k < slots; k++) {
                for (auto sample = 0uz; sample < 36; sample++) {
                    made.long_cosines[k][sample] = static_cast<float>(
                        std::cos(std::numbers::pi / 72 * ((2.0 * static_cast<double>(sample)) + 1 + 18) *
                                 ((2.0 * static_cast<double>(k)) + 1)) /
                        9);
                }
            }
            for (auto k = 0uz; k < 6; k++) {
                for (auto sample = 0uz; sample < 12; sample++) {
                    made.short_cosines[k][sample] = static_cast<float>(
                        std::cos(std::numbers::pi / 24 * ((2.0 * static_cast<double>(sample)) + 1 + 6) *
                                 ((2.0 * static_cast<double>(k)) + 1)) /
                        3);
                }
            }
            for (auto table = 0uz; table < layer3::pair_tables.size(); table++) {
                const auto& pairs = layer3::pair_tables[table];
                for (auto first = 0uz; first < pairs.size; first++) {
                    for (auto second = 0uz; second < pairs.size; second++) {
                        made.pair_lengths[table][(first * 16) + second] =
                            pairs.codes[(first * pairs.size) + second].length;
                    }
                }
            }
            for (auto table = 0uz; table < 2; table++) {
                for (auto i = 0uz; i < 16; i++) {
                    made.quad_lengths[table][i] = layer3::quad_tables[table][i].length;
                }
            }
            for (auto i = 0uz; i < made.powers.size(); i++) {
                made.powers[i] = static_cast<float>(std::pow(static_cast<double>(i), 4.0 / 3.0));
            }

            return made;
        }

        auto encoding() -> const encoder_tables& {
            static const auto made = make_encoder_tables();
            return made;
        }

        auto bark_of(double frequency) -> double {
            return (13.0 * std::atan(0.00076 * frequency)) +
                   (3.5 * std::atan(std::pow(frequency / 7'500.0, 2.0)));
        }

        auto ath_of(double frequency) -> double {
            const auto khz = std::max(frequency, 20.0) / 1'000.0;
            const auto level = (3.64 * std::pow(khz, -0.8)) -
                               (6.5 * std::exp(-0.6 * std::pow(khz - 3.3, 2.0))) +
                               (0.001 * std::pow(khz, 4.0));
            return std::pow(10.0, (std::min(level, 96.0) - full_scale_level) / 10.0);
        }

        auto spread(double distance) -> double {
            const auto shifted = distance + 0.474;
            return std::pow(10.0,
                            (15.81 + (7.5 * shifted) - (17.5 * std::sqrt(1.0 + (shifted * shifted)))) / 10.0);
        }

        auto make_layout(const detail::mp3_header& header, bool short_blocks) -> layout {
            const auto index = layer3::frequency_index(header);
            const auto spacing = static_cast<double>(header.rate) / 2.0 /
                                 static_cast<double>(short_blocks ? short_lines : lines);
            const auto bark_at = [&](std::size_t line) -> double {
                return bark_of(spacing * static_cast<double>(line));
            };

            auto made = layout{};
            const auto add = [&](std::size_t sfb, std::size_t window, std::size_t start, std::size_t first,
                                 std::size_t count) -> void {
                const auto band_index = static_cast<std::uint8_t>(made.bands.size());
                made.bands.push_back({
                    .start = static_cast<std::uint16_t>(start),
                    .end = static_cast<std::uint16_t>(start + count),
                    .scalefactor = static_cast<std::uint8_t>(sfb),
                    .window = static_cast<std::uint8_t>(window),
                });
                for (auto from = 0uz; from < count;) {
                    auto until = from + 1;
                    while (until < count && bark_at(first + until) - bark_at(first + from) < 1.0 / 3.0) {
                        until++;
                    }

                    auto quietest = ath_of(spacing * (static_cast<double>(first + from) + 0.5));
                    for (auto line = first + from; line < first + until; line++) {
                        quietest = std::min(quietest, ath_of(spacing * (static_cast<double>(line) + 0.5)));
                    }

                    made.partitions.push_back({
                        .start = static_cast<std::uint16_t>(start + from),
                        .end = static_cast<std::uint16_t>(start + until),
                        .band = band_index,
                        .bark = static_cast<float>(
                            bark_of(spacing * (static_cast<double>(first) +
                                               (static_cast<double>(from + until) / 2.0)))),
                        .ath =
                            static_cast<float>(quietest * (bark_at(first + until) - bark_at(first + from))),
                    });
                    from = until;
                }
            };

            if (short_blocks) {
                const auto& edges = layer3::short_bands[index];
                for (auto sfb = 0uz; sfb < layer3::short_band_count; sfb++) {
                    const auto width = std::size_t{edges[sfb + 1]} - edges[sfb];
                    for (auto window = 0uz; window < 3; window++) {
                        add(sfb, window, (3 * edges[sfb]) + (window * width), edges[sfb], width);
                    }
                }
            } else {
                const auto& edges = layer3::long_bands[index];
                for (auto sfb = 0uz; sfb < layer3::long_band_count; sfb++) {
                    add(sfb, 0, edges[sfb], edges[sfb], std::size_t{edges[sfb + 1]} - edges[sfb]);
                }
            }

            const auto count = made.partitions.size();
            made.spreading.assign(count * count, 0.0F);
            for (auto target = 0uz; target < count; target++) {
                const auto row = std::span{made.spreading}.subspan(target * count, count);
                const auto& masked = made.partitions[target];
                for (auto source = 0uz; source < count; source++) {
                    const auto& masker = made.partitions[source];
                    if (made.bands[masked.band].window == made.bands[masker.band].window) {
                        row[source] =
                            static_cast<float>(spread(static_cast<double>(masked.bark) - masker.bark));
                    }
                }

                const auto total = std::accumulate(row.begin(), row.end(), 0.0F);
                std::ranges::transform(row, row.begin(),
                                       [&](float weight) -> float { return weight / total; });
            }

            return made;
        }

        struct channel_state {
            std::array<float, 512> history{};
            subband_block previous{};
            std::array<float, layer3::long_band_count> thresholds{};
            std::array<float, segments> energies{};
            float last_sample{};
        };

        auto analyse(channel_state& channel, std::span<const float> input, subband_block& into) -> void {
            const auto& made = encoding();
            auto& history = channel.history;
            for (auto slot = 0uz; slot < slots; slot++) {
                std::ranges::copy_backward(std::span{history}.first(history.size() - 32), history.end());
                for (auto i = 0uz; i < 32; i++) {
                    history[31 - i] = input[(slot * 32) + i];
                }

                auto folded = std::array<float, 64>{};
                for (auto i = 0uz; i < 64; i++) {
                    for (auto j = 0uz; j < 8; j++) {
                        folded[i] += made.window[i + (64 * j)] * history[i + (64 * j)];
                    }
                }
                for (auto k = 0uz; k < subbands; k++) {
                    auto sum = 0.0F;
                    for (auto i = 0uz; i < 64; i++) {
                        sum += made.matrix[k][i] * folded[i];
                    }

                    into[k][slot] = (k % 2 == 1 && slot % 2 == 1) ? -sum : sum;
                }
            }
        }

        auto transform(channel_state& channel, const subband_block& samples, std::uint8_t type,
                       spectrum& into) -> void {
            const auto& made = encoding();
            const auto& shapes = layer3::transforms();
            for (auto band = 0uz; band < subbands; band++) {
                auto joined = std::array<float, 36>{};
                std::ranges::copy(channel.previous[band], joined.begin());
                std::ranges::copy(samples[band], joined.begin() + slots);
                channel.previous[band] = samples[band];

                if (type == 2) {
                    for (auto window = 0uz; window < 3; window++) {
                        for (auto k = 0uz; k < 6; k++) {
                            auto sum = 0.0F;
                            for (auto sample = 0uz; sample < 12; sample++) {
                                sum += shapes.short_window[sample] * joined[6 + (6 * window) + sample] *
                                       made.short_cosines[k][sample];
                            }

                            into[(band * slots) + (window * 6) + k] = sum;
                        }
                    }
                    continue;
                }

                const auto& window = shapes.block_windows[type];
                for (auto k = 0uz; k < slots; k++) {
                    auto sum = 0.0F;
                    for (auto sample = 0uz; sample < 36; sample++) {
                        sum += window[sample] * joined[sample] * made.long_cosines[k][sample];
                    }

                    into[(band * slots) + k] = sum;
                }
            }
            if (type == 2) {
                return;
            }

            for (auto boundary = 1uz; boundary < subbands; boundary++) {
                for (auto i = 0uz; i < 8; i++) {
                    const auto below = (boundary * slots) - 1 - i;
                    const auto above = (boundary * slots) + i;
                    const auto lower = into[below];
                    const auto upper = into[above];
                    into[below] = (lower * shapes.alias_cs[i]) + (upper * shapes.alias_ca[i]);
                    into[above] = (upper * shapes.alias_cs[i]) - (lower * shapes.alias_ca[i]);
                }
            }
        }

        auto reorder_short(const detail::mp3_header& header, const spectrum& hybrid, spectrum& into) -> void {
            const auto& edges = layer3::short_bands[layer3::frequency_index(header)];
            for (auto sfb = 0uz; sfb < layer3::short_band_count; sfb++) {
                const auto width = std::size_t{edges[sfb + 1]} - edges[sfb];
                for (auto window = 0uz; window < 3; window++) {
                    for (auto line = 0uz; line < width; line++) {
                        const auto frequency = edges[sfb] + line;
                        into[(3 * edges[sfb]) + (window * width) + line] =
                            hybrid[((frequency / 6) * slots) + (window * 6) + (frequency % 6)];
                    }
                }
            }
        }

        auto attack(channel_state& channel, std::span<const float> region) -> bool {
            auto found = false;
            for (auto segment = 0uz; segment < segments; segment++) {
                auto energy = 0.0F;
                for (const auto sample : region.subspan(segment * segment_length, segment_length)) {
                    const auto difference = sample - channel.last_sample;
                    energy += difference * difference;
                    channel.last_sample = sample;
                }

                const auto earlier = std::accumulate(channel.energies.begin(), channel.energies.end(), 0.0F) /
                                     static_cast<float>(segments);
                found = found || energy > attack_ratio * std::max(earlier, quiet_segment * segment_length);
                std::ranges::copy(std::span{channel.energies}.subspan(1), channel.energies.begin());
                channel.energies.back() = energy;
            }

            return found;
        }

        auto band_energy(const spectrum& values, const band& range) -> float {
            auto energy = 0.0F;
            for (auto i = std::size_t{range.start}; i < range.end; i++) {
                energy += values[i] * values[i];
            }

            return energy;
        }

        auto tonality(const spectrum& values, std::span<const band> bands, std::size_t index) -> float {
            auto from = index;
            auto until = index + 1;
            while (from > 0 && bands[from - 1].window == bands[index].window &&
                   bands[until - 1].end - bands[from].start < 12) {
                from--;
            }
            while (until < bands.size() && bands[until].window == bands[index].window &&
                   bands[until - 1].end - bands[from].start < 12) {
                until++;
            }

            auto logarithms = 0.0;
            auto sum = 0.0;
            auto count = 0.0;
            for (const auto& neighbour : bands.subspan(from, until - from)) {
                for (auto i = std::size_t{neighbour.start}; i < neighbour.end; i++) {
                    const auto power = (static_cast<double>(values[i]) * values[i]) + 1e-12;
                    logarithms += std::log(power);
                    sum += power;
                    count += 1;
                }
            }

            const auto flatness = 10.0 * std::log10(std::exp(logarithms / count) / (sum / count));
            return static_cast<float>(std::clamp((-flatness - 6.0) / 15.0, 0.0, 1.0));
        }

        auto thresholds(const spectrum& values, const layout& shape, std::span<float> energies,
                        std::span<float> into) -> void {
            const auto& bands = shape.bands;
            const auto& partitions = shape.partitions;
            const auto count = partitions.size();
            auto tones = std::array<float, most_bands>{};
            for (auto i = 0uz; i < bands.size(); i++) {
                energies[i] = band_energy(values, bands[i]);
                tones[i] = tonality(values, bands, i);
                into[i] = 0.0F;
            }

            auto parts = std::vector<float>(count);
            for (auto target = 0uz; target < count; target++) {
                for (auto line = std::size_t{partitions[target].start}; line < partitions[target].end;
                     line++) {
                    parts[target] += values[line] * values[line];
                }
            }
            for (auto target = 0uz; target < count; target++) {
                const auto row = std::span{shape.spreading}.subspan(target * count, count);
                const auto masking = std::inner_product(row.begin(), row.end(), parts.begin(), 0.0F);
                const auto& masked = partitions[target];
                const auto tone = static_cast<double>(tones[masked.band]);
                const auto offset = (tone * std::clamp(14.5 + static_cast<double>(masked.bark), 18.0, 28.0)) +
                                    ((1.0 - tone) * 6.0);
                into[masked.band] +=
                    std::max(static_cast<float>(masking * std::pow(10.0, -offset / 10.0)), masked.ath);
            }
        }

        auto entropy(std::span<const float> energies, std::span<const float> limits,
                     std::span<const band> bands) -> double {
            auto bits = 0.0;
            for (auto i = 0uz; i < bands.size(); i++) {
                if (energies[i] > limits[i]) {
                    bits += 0.5 * (bands[i].end - bands[i].start) * std::log2(energies[i] / limits[i]);
                }
            }

            return bits;
        }

        struct region_choice {
            std::uint8_t table{};
            std::uint32_t bits{};
        };

        auto pair_bits(const quantized& values, std::size_t from, std::size_t until, std::size_t table)
            -> std::uint32_t {
            const auto& lengths = encoding().pair_lengths[table];
            const auto linbits = layer3::pair_tables[table].linbits;
            auto bits = 0U;
            for (auto i = from; i < until; i += 2) {
                const auto first = static_cast<std::uint32_t>(std::abs(values[i]));
                const auto second = static_cast<std::uint32_t>(std::abs(values[i + 1]));
                bits += lengths[(std::min(first, 15U) * 16) + std::min(second, 15U)];
                bits += (first != 0 ? 1U : 0U) + (second != 0 ? 1U : 0U);
                bits += (first >= 15 ? linbits : 0U) + (second >= 15 ? linbits : 0U);
            }

            return bits;
        }

        auto choose_table(const quantized& values, std::size_t from, std::size_t until) -> region_choice {
            auto largest = 0U;
            for (auto i = from; i < until; i++) {
                largest = std::max(largest, static_cast<std::uint32_t>(std::abs(values[i])));
            }
            if (largest == 0) {
                return {};
            }

            auto candidates = std::array<std::uint8_t, 3>{};
            auto count = 0uz;
            if (largest <= 15) {
                constexpr auto tiers = std::to_array<std::pair<std::uint32_t, std::array<std::uint8_t, 3>>>({
                    {1, {1, 1, 1}},
                    {2, {2, 3, 3}},
                    {3, {5, 6, 6}},
                    {5, {7, 8, 9}},
                    {7, {10, 11, 12}},
                    {15, {13, 15, 15}},
                });
                const auto tier = std::ranges::find_if(
                    tiers, [&](const auto& entry) -> bool { return largest <= entry.first; });
                candidates = tier->second;
                count = 3;
            } else {
                const auto needed = static_cast<std::uint32_t>(std::bit_width(largest - 15));
                for (const auto first : {16uz, 24uz}) {
                    for (auto table = first; table < first + 8; table++) {
                        if (layer3::pair_tables[table].linbits >= needed) {
                            candidates[count] = static_cast<std::uint8_t>(table);
                            count++;
                            break;
                        }
                    }
                }
            }

            auto best = region_choice{.table = 0, .bits = ~0U};
            for (const auto table : std::span{candidates}.first(count)) {
                const auto bits = pair_bits(values, from, until, table);
                if (bits < best.bits) {
                    best = {.table = table, .bits = bits};
                }
            }

            return best;
        }

        struct granule_code {
            layer3::granule side;
            quantized values{};
            std::array<std::uint8_t, most_bands> scalefactors{};
            std::array<std::uint8_t, 4> slen{};
            std::array<std::uint8_t, 4> group_sizes{};
            std::uint32_t part2_bits{};
            std::uint32_t part3_bits{};
        };

        struct spectrum_split {
            std::size_t big_end;
            std::size_t count1_end;
        };

        auto split_of(const quantized& values) -> spectrum_split {
            auto last = lines;
            while (last > 0 && values[last - 1] == 0) {
                last--;
            }

            last += last % 2;
            auto big_end = last;
            while (big_end >= 4 && std::abs(values[big_end - 1]) <= 1 && std::abs(values[big_end - 2]) <= 1 &&
                   std::abs(values[big_end - 3]) <= 1 && std::abs(values[big_end - 4]) <= 1) {
                big_end -= 4;
            }

            return {.big_end = big_end, .count1_end = last};
        }

        auto count1_bits(const quantized& values, const spectrum_split& split, bool table_b)
            -> std::uint32_t {
            const auto& lengths = encoding().quad_lengths[table_b ? 1 : 0];
            auto bits = 0U;
            for (auto i = split.big_end; i < split.count1_end; i += 4) {
                auto index = 0uz;
                for (auto k = 0uz; k < 4; k++) {
                    const auto value = std::abs(values[i + k]);
                    index = (index << 1) | static_cast<std::size_t>(value);
                    bits += value != 0 ? 1U : 0U;
                }

                bits += lengths[index];
            }

            return bits;
        }

        auto huffman_bits(const detail::mp3_header& header, granule_code& code, bool search)
            -> std::uint32_t {
            auto& side = code.side;
            const auto split = split_of(code.values);
            side.big_values = static_cast<std::uint32_t>(split.big_end / 2);
            side.count1_table =
                count1_bits(code.values, split, true) < count1_bits(code.values, split, false);
            auto bits = count1_bits(code.values, split, side.count1_table);

            if (side.window_switching) {
                const auto boundary =
                    std::min<std::size_t>(layer3::regions_of(header, side).first_end, split.big_end);
                const auto first = choose_table(code.values, 0, boundary);
                const auto second = choose_table(code.values, boundary, split.big_end);
                side.table_select = {first.table, second.table, 0};
                return bits + first.bits + second.bits;
            }

            auto best = std::array<region_choice, 3>{};
            auto best_bits = ~0U;
            auto best_counts = std::pair<std::uint8_t, std::uint8_t>{};
            const auto evaluate = [&](std::size_t first_count, std::size_t second_count) -> void {
                auto candidate = side;
                candidate.region0_count = static_cast<std::uint8_t>(first_count);
                candidate.region1_count = static_cast<std::uint8_t>(second_count);
                const auto regions = layer3::regions_of(header, candidate);
                const auto first_end = std::min<std::size_t>(regions.first_end, split.big_end);
                const auto second_end = std::min<std::size_t>(regions.second_end, split.big_end);
                const auto chosen = std::array<region_choice, 3>{
                    choose_table(code.values, 0, first_end),
                    choose_table(code.values, first_end, second_end),
                    choose_table(code.values, second_end, split.big_end),
                };
                const auto total = chosen[0].bits + chosen[1].bits + chosen[2].bits;
                if (total < best_bits) {
                    best_bits = total;
                    best = chosen;
                    best_counts = {candidate.region0_count, candidate.region1_count};
                }
            };
            if (search) {
                for (auto first_count = 0uz; first_count < 16; first_count++) {
                    for (auto second_count = 0uz; second_count < 8; second_count++) {
                        evaluate(first_count, second_count);
                    }
                }
            } else {
                const auto& edges = layer3::long_bands[layer3::frequency_index(header)];
                auto used = 0uz;
                while (used < layer3::long_band_count && edges[used] < split.big_end) {
                    used++;
                }

                const auto first_count = std::min(15uz, used / 3);
                evaluate(first_count, std::min(7uz, (used - first_count) / 2));
            }

            side.region0_count = best_counts.first;
            side.region1_count = best_counts.second;
            side.table_select = {best[0].table, best[1].table, best[2].table};
            return bits + best_bits;
        }

        auto groups_of(const detail::mp3_header& header, bool short_blocks) -> std::array<std::uint8_t, 4> {
            if (header.version == 1) {
                return short_blocks ? std::array<std::uint8_t, 4>{18, 18, 0, 0}
                                    : std::array<std::uint8_t, 4>{11, 10, 0, 0};
            }

            return layer3::lsf_partitions[0][short_blocks ? 1 : 0];
        }

        auto group_limits(const detail::mp3_header& header) -> std::array<std::uint8_t, 4> {
            return header.version == 1 ? std::array<std::uint8_t, 4>{4, 3, 0, 0}
                                       : std::array<std::uint8_t, 4>{4, 4, 3, 3};
        }

        auto choose_scalefactor_coding(const detail::mp3_header& header, granule_code& code) -> bool {
            auto needed = std::array<std::uint8_t, 4>{};
            auto index = 0uz;
            for (auto group = 0uz; group < 4; group++) {
                for (auto i = 0uz; i < code.group_sizes[group]; i++, index++) {
                    needed[group] = std::max(
                        needed[group], static_cast<std::uint8_t>(std::bit_width(code.scalefactors[index])));
                }
            }

            const auto limits = group_limits(header);
            for (auto group = 0uz; group < 4; group++) {
                if (needed[group] > limits[group]) {
                    return false;
                }
            }

            if (header.version == 1) {
                auto best = ~0U;
                for (auto choice = 0uz; choice < layer3::slen.size(); choice++) {
                    const auto& pair = layer3::slen[choice];
                    if (pair[0] < needed[0] || pair[1] < needed[1]) {
                        continue;
                    }

                    const auto bits = (std::uint32_t{code.group_sizes[0]} * pair[0]) +
                                      (std::uint32_t{code.group_sizes[1]} * pair[1]);
                    if (bits < best) {
                        best = bits;
                        code.side.scalefac_compress = static_cast<std::uint32_t>(choice);
                        code.slen = {pair[0], pair[1], 0, 0};
                    }
                }

                code.part2_bits = best;
                return true;
            }

            code.slen = needed;
            code.side.scalefac_compress = (((std::uint32_t{needed[0]} * 5) + needed[1]) << 4) +
                                          (std::uint32_t{needed[2]} << 2) + needed[3];
            code.part2_bits = 0;
            for (auto group = 0uz; group < 4; group++) {
                code.part2_bits += std::uint32_t{code.group_sizes[group]} * needed[group];
            }

            return true;
        }

        auto quarters_of(const granule_code& code, std::size_t index, const band& range) -> int {
            const auto boost = code.side.preflag ? layer3::pretab[range.scalefactor] : 0;
            return static_cast<int>(code.side.global_gain) - 210 -
                   ((code.side.scalefac_scale ? 4 : 2) * (code.scalefactors[index] + boost));
        }

        auto quantize(std::span<const band> bands, const spectrum& magnitudes, granule_code& code) -> bool {
            code.values.fill(0);
            for (auto i = 0uz; i < bands.size(); i++) {
                const auto& range = bands[i];
                const auto scale = std::exp2(-0.1875F * static_cast<float>(quarters_of(code, i, range)));
                for (auto line = std::size_t{range.start}; line < range.end; line++) {
                    const auto value = (std::abs(magnitudes[line]) * scale) + quantizer_bias;
                    if (value > static_cast<float>(largest_value)) {
                        return false;
                    }

                    const auto quantized = static_cast<std::int32_t>(value);
                    code.values[line] = magnitudes[line] < 0.0F ? -quantized : quantized;
                }
            }

            return true;
        }

        auto noise(std::span<const band> bands, const spectrum& values, const granule_code& code,
                   std::span<float> into) -> void {
            const auto& powers = encoding().powers;
            for (auto i = 0uz; i < bands.size(); i++) {
                const auto& range = bands[i];
                const auto scale = std::exp2(0.25F * static_cast<float>(quarters_of(code, i, range)));
                auto sum = 0.0F;
                for (auto line = std::size_t{range.start}; line < range.end; line++) {
                    const auto restored =
                        powers[static_cast<std::size_t>(std::abs(code.values[line]))] * scale;
                    const auto difference = std::abs(values[line]) - restored;
                    sum += difference * difference;
                }

                into[i] = sum;
            }
        }

        auto fits(const detail::mp3_header& header, std::span<const band> bands, const spectrum& magnitudes,
                  granule_code& code, std::uint32_t budget) -> bool {
            if (!quantize(bands, magnitudes, code)) {
                return false;
            }

            code.part3_bits = huffman_bits(header, code, false);
            return code.part2_bits + code.part3_bits <= budget;
        }

        auto inner_loop(const detail::mp3_header& header, std::span<const band> bands,
                        const spectrum& magnitudes, granule_code& code, std::uint32_t budget) -> bool {
            auto low = 0;
            auto high = 255;
            code.side.global_gain = 255;
            if (!fits(header, bands, magnitudes, code, budget)) {
                return false;
            }

            while (low < high) {
                const auto middle = (low + high) / 2;
                code.side.global_gain = static_cast<std::uint32_t>(middle);
                if (fits(header, bands, magnitudes, code, budget)) {
                    high = middle;
                } else {
                    low = middle + 1;
                }
            }

            code.side.global_gain = static_cast<std::uint32_t>(high);
            return fits(header, bands, magnitudes, code, budget);
        }

        auto outer_loop(const detail::mp3_header& header, std::span<const band> bands, const spectrum& values,
                        std::span<const float> limits, granule_code& code, std::uint32_t budget) -> void {
            auto magnitudes = spectrum{};
            auto silent = true;
            for (auto i = 0uz; i < lines; i++) {
                magnitudes[i] = std::copysign(std::pow(std::abs(values[i]), 0.75F), values[i]);
                silent = silent && values[i] == 0.0F;
            }

            code.group_sizes = groups_of(header, code.side.short_blocks());
            static_cast<void>(choose_scalefactor_coding(header, code));
            if (silent || !inner_loop(header, bands, magnitudes, code, budget)) {
                code.values.fill(0);
                code.side.global_gain = 0;
                code.part3_bits = huffman_bits(header, code, true);
                return;
            }

            const auto last_factor =
                (code.side.short_blocks() ? layer3::short_band_count : layer3::long_band_count) - 1;
            auto best = code;
            auto best_excess = std::numeric_limits<float>::max();
            auto errors = std::array<float, most_bands>{};
            for (auto iteration = 0; iteration < most_iterations; iteration++) {
                noise(bands, values, code, errors);
                auto excess = 0.0F;
                for (auto i = 0uz; i < bands.size(); i++) {
                    const auto ratio = errors[i] / limits[i];
                    if (ratio > 1.0F) {
                        excess += std::log10(ratio);
                    }
                }
                if (excess < best_excess) {
                    best_excess = excess;
                    best = code;
                }

                auto next = code;
                auto amplified = false;
                for (auto i = 0uz; i < bands.size(); i++) {
                    if (bands[i].scalefactor < last_factor && errors[i] > limits[i]) {
                        next.scalefactors[i]++;
                        amplified = true;
                    }
                }
                if (!amplified) {
                    break;
                }
                if (!choose_scalefactor_coding(header, next)) {
                    if (next.side.scalefac_scale) {
                        break;
                    }

                    next.side.scalefac_scale = true;
                    for (auto& factor : next.scalefactors) {
                        factor = static_cast<std::uint8_t>((factor + 1) / 2);
                    }
                    if (!choose_scalefactor_coding(header, next)) {
                        break;
                    }
                }
                if (next.part2_bits >= budget || !inner_loop(header, bands, magnitudes, next, budget)) {
                    break;
                }

                code = next;
            }

            code = best;
            code.part3_bits = huffman_bits(header, code, true);
        }

        auto write_granule(const detail::mp3_header& header, const granule_code& code,
                           detail::bit_writer& bits) -> void {
            auto index = 0uz;
            for (auto group = 0uz; group < 4; group++) {
                for (auto i = 0uz; i < code.group_sizes[group]; i++, index++) {
                    bits.bits(code.scalefactors[index], code.slen[group]);
                }
            }

            const auto put = [&](std::uint32_t magnitude, std::uint32_t linbits, bool negative) -> void {
                if (magnitude >= 15 && linbits != 0) {
                    bits.bits(magnitude - 15, linbits);
                }
                if (magnitude != 0) {
                    bits.bits(negative ? 1 : 0, 1);
                }
            };

            const auto regions = layer3::regions_of(header, code.side);
            const auto big_end = std::size_t{code.side.big_values} * 2;
            for (auto i = 0uz; i < big_end; i += 2) {
                const auto region =
                    (i < regions.first_end ? 0uz : 1uz) + (i < regions.second_end ? 0uz : 1uz);
                const auto selected = code.side.table_select[region];
                if (selected == 0) {
                    continue;
                }

                const auto& table = layer3::pair_tables[selected];
                const auto first = static_cast<std::uint32_t>(std::abs(code.values[i]));
                const auto second = static_cast<std::uint32_t>(std::abs(code.values[i + 1]));
                const auto symbol = table.codes[(std::min(first, 15U) * table.size) + std::min(second, 15U)];
                bits.bits(symbol.code, symbol.length);
                put(first, table.linbits, code.values[i] < 0);
                put(second, table.linbits, code.values[i + 1] < 0);
            }

            const auto split = split_of(code.values);
            const auto& quads = layer3::quad_tables[code.side.count1_table ? 1 : 0];
            for (auto i = split.big_end; i < split.count1_end; i += 4) {
                auto quad = 0uz;
                for (auto k = 0uz; k < 4; k++) {
                    quad = (quad << 1) | static_cast<std::size_t>(std::abs(code.values[i + k]));
                }

                bits.bits(quads[quad].code, quads[quad].length);
                for (auto k = 0uz; k < 4; k++) {
                    if (code.values[i + k] != 0) {
                        bits.bits(code.values[i + k] < 0 ? 1 : 0, 1);
                    }
                }
            }
        }

        auto cutoff_of(std::uint32_t bitrate, std::uint32_t channels, std::uint32_t rate) -> double {
            constexpr auto table = std::to_array<std::pair<double, double>>({
                {8, 2'500},
                {16, 4'000},
                {24, 5'500},
                {32, 7'000},
                {48, 9'500},
                {64, 11'500},
                {80, 13'500},
                {96, 15'000},
                {112, 16'000},
                {128, 17'000},
                {160, 18'000},
                {192, 19'000},
                {224, 19'500},
                {256, 20'000},
                {320, 20'500},
            });
            const auto per_pair = static_cast<double>(bitrate) / 1'000.0 * 2.0 / channels;
            auto cutoff = table.back().second;
            for (auto i = 1uz; i < table.size(); i++) {
                if (per_pair <= table[i].first) {
                    const auto [low_rate, low_cut] = table[i - 1];
                    const auto [high_rate, high_cut] = table[i];
                    cutoff = low_cut + ((high_cut - low_cut) * (std::max(per_pair, low_rate) - low_rate) /
                                        (high_rate - low_rate));
                    break;
                }
            }

            return std::min(cutoff, static_cast<double>(rate) * 0.48);
        }
    } // namespace

    struct mp3::encoder::state {
        media::audio_stream stream;
        detail::mp3_header header;
        std::uint32_t channels;
        std::uint32_t granules;
        std::uint32_t frame_bytes;
        std::uint32_t padding_step;
        std::uint32_t padding_rest{};
        std::size_t cutoff;
        layout long_layout;
        layout short_layout;
        std::array<std::vector<float>, 2> pending;
        std::array<channel_state, 2> analysis{};
        std::uint8_t previous_type{};
        bool next_short{};
    };

    mp3::encoder::encoder(std::unique_ptr<encoder::state> state) noexcept : m_state(std::move(state)) {}
    mp3::encoder::encoder(encoder&& other) noexcept = default;
    auto mp3::encoder::operator=(encoder&& other) noexcept -> encoder& = default;
    mp3::encoder::~encoder() = default;

    auto mp3::encoder::make(const media::sound_info& info, const mp3& settings)
        -> std::expected<encoder, rei::error> {
        if (info.channels.count < 1 || info.channels.count > 2 ||
            info.channels != detail::named_layout(info.channels.count)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("MP3 carries mono or stereo, not {} channels with speakers 0x{:x}",
                            info.channels.count, info.channels.speakers),
            });
        }

        const auto index =
            static_cast<std::size_t>(std::ranges::find(layer3::rates, info.rate) - layer3::rates.begin());
        if (index == layer3::rates.size()) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format(
                    "MP3 has sample rates of 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100 and "
                    "48000 Hz, not {} Hz",
                    info.rate),
            });
        }

        const auto version = static_cast<std::uint8_t>((index / 3) + 1);
        const auto choices = detail::mp3_bitrates(version, 3).subspan(1);
        const auto bitrate =
            settings.bitrate.value_or(stereo_bitrates[version - 1] / (info.channels.count == 1 ? 2 : 1));
        const auto choice =
            static_cast<std::size_t>(std::ranges::find(choices, bitrate / 1'000) - choices.begin());
        if (bitrate % 1'000 != 0 || choice == choices.size()) {
            auto listed = std::string{};
            for (const auto allowed : choices) {
                listed += std::format("{}{}", listed.empty() ? "" : ", ", allowed);
            }

            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("MP3 at {} Hz has bitrates of {} kbit/s, not {} bit/s", info.rate, listed,
                            bitrate),
            });
        }

        const auto header = detail::mp3_header{
            .version = version,
            .layer = 3,
            .checksum = false,
            .bitrate_index = static_cast<std::uint8_t>(choice + 1),
            .rate_index = static_cast<std::uint8_t>(index % 3),
            .bitrate = bitrate,
            .rate = info.rate,
            .padding = false,
            .private_bit = false,
            .mode = static_cast<std::uint8_t>(info.channels.count == 1 ? 3 : 1),
            .mode_extension = 0,
            .copyright = false,
            .original = false,
            .emphasis = 0,
            .channels = static_cast<std::uint8_t>(info.channels.count),
            .samples = version == 1 ? 1'152U : 576U,
            .size = 0,
        };
        const auto scaled_bytes = std::uint64_t{header.samples} / 8 * bitrate;
        const auto cutoff = cutoff_of(bitrate, info.channels.count, info.rate) / (info.rate / 2.0) * lines;
        auto made = std::make_unique<encoder::state>(encoder::state{
            .stream = {},
            .header = header,
            .channels = info.channels.count,
            .granules = layer3::granules(header),
            .frame_bytes = static_cast<std::uint32_t>(scaled_bytes / info.rate),
            .padding_step = static_cast<std::uint32_t>(scaled_bytes % info.rate),
            .cutoff = std::min(lines, static_cast<std::size_t>(cutoff)),
            .long_layout = make_layout(header, false),
            .short_layout = make_layout(header, true),
            .pending = {},
        });
        made->stream = media::audio_stream{
            .codec = "mp3",
            .config = {},
            .sound = {.rate = info.rate, .channels = detail::named_layout(info.channels.count)},
            .depth = std::nullopt,
            .time_base = {.numerator = 1, .denominator = info.rate},
            .priming = encoder_priming,
            .preroll = 0,
            .duration = std::nullopt,
        };
        made->stream.preroll = detail::preroll_of(made->stream);
        for (auto channel = 0uz; channel < info.channels.count; channel++) {
            made->pending[channel].assign(lines, 0.0F);
        }

        return encoder{std::move(made)};
    }

    auto mp3::encoder::stream() const noexcept -> const media::audio_stream& {
        return m_state->stream;
    }

    auto mp3::encoder::block() const noexcept -> media::ticks {
        return m_state->header.samples;
    }

    auto mp3::encoder::encode(std::span<const float> block, std::vector<std::byte>& into)
        -> std::expected<void, rei::error> {
        auto& state = *m_state;
        const auto channels = std::size_t{state.channels};
        const auto samples = std::size_t{state.header.samples};
        if (block.size() != samples * channels) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("an MP3 encoder takes blocks of {} samples, not {}", samples,
                            block.size() / channels),
            });
        }

        for (auto channel = 0uz; channel < channels; channel++) {
            for (auto i = 0uz; i < samples; i++) {
                const auto value = block[(i * channels) + channel];
                state.pending[channel].push_back(std::isnan(value) ? 0.0F : std::clamp(value, -1.0F, 1.0F));
            }
        }

        auto header = state.header;
        state.padding_rest += state.padding_step;
        header.padding = state.padding_rest >= header.rate;
        if (header.padding) {
            state.padding_rest -= header.rate;
        }

        const auto frame_bytes = state.frame_bytes + (header.padding ? 1U : 0U);
        const auto granules = std::size_t{state.granules};
        auto spectra = std::array<std::array<spectrum, 2>, 2>{};
        auto types = std::array<std::uint8_t, 2>{};
        for (auto granule = 0uz; granule < granules; granule++) {
            auto attacked = false;
            for (auto channel = 0uz; channel < channels; channel++) {
                const auto region =
                    std::span{state.pending[channel]}.subspan((granule * lines) + attack_offset, lines);
                attacked = attack(state.analysis[channel], region) || attacked;
            }

            auto type = static_cast<std::uint8_t>(attacked ? 1 : 0);
            if (state.previous_type == 1 || state.previous_type == 2) {
                type = state.next_short || attacked ? 2 : 3;
            }

            types[granule] = type;
            state.previous_type = type;
            state.next_short = attacked;
            for (auto channel = 0uz; channel < channels; channel++) {
                auto subband = subband_block{};
                analyse(state.analysis[channel],
                        std::span{state.pending[channel]}.subspan(granule * lines, lines), subband);
                auto hybrid = spectrum{};
                transform(state.analysis[channel], subband, type, hybrid);
                if (type == 2) {
                    for (auto window = 0uz; window < 3; window++) {
                        for (auto line = state.cutoff / 3; line < short_lines; line++) {
                            hybrid[((line / 6) * slots) + (window * 6) + (line % 6)] = 0.0F;
                        }
                    }

                    reorder_short(header, hybrid, spectra[granule][channel]);
                } else {
                    std::ranges::fill(std::span{hybrid}.subspan(state.cutoff), 0.0F);
                    spectra[granule][channel] = hybrid;
                }
            }
        }
        for (auto channel = 0uz; channel < channels; channel++) {
            auto& pending = state.pending[channel];
            pending.erase(pending.begin(), pending.begin() + static_cast<std::ptrdiff_t>(granules * lines));
        }

        const auto shape_of = [&](std::size_t granule) -> const layout& {
            return types[granule] == 2 ? state.short_layout : state.long_layout;
        };
        auto energies = std::array<std::array<std::array<float, most_bands>, 2>, 2>{};
        auto limits = std::array<std::array<std::array<float, most_bands>, 2>, 2>{};
        auto entropies = std::array<std::array<double, 2>, 2>{};
        for (auto granule = 0uz; granule < granules; granule++) {
            const auto& shape = shape_of(granule);
            for (auto channel = 0uz; channel < channels; channel++) {
                thresholds(spectra[granule][channel], shape, energies[granule][channel],
                           limits[granule][channel]);
                auto& previous = state.analysis[channel].thresholds;
                if (types[granule] == 2) {
                    previous.fill(0.0F);
                } else {
                    for (auto i = 0uz; i < shape.bands.size(); i++) {
                        if (previous[i] > 0.0F) {
                            limits[granule][channel][i] =
                                std::min(limits[granule][channel][i], 2.0F * previous[i]);
                        }

                        previous[i] = limits[granule][channel][i];
                    }
                }

                entropies[granule][channel] =
                    entropy(energies[granule][channel], limits[granule][channel], shape.bands);
            }
        }

        if (channels == 2) {
            auto separate = 0.0;
            auto joint = 0.0;
            auto mid_side = std::array<std::array<spectrum, 2>, 2>{};
            auto joint_limits = std::array<std::array<float, most_bands>, 2>{};
            auto joint_energies = std::array<std::array<std::array<float, most_bands>, 2>, 2>{};
            auto joint_entropies = std::array<std::array<double, 2>, 2>{};
            for (auto granule = 0uz; granule < granules; granule++) {
                const auto& bands = shape_of(granule).bands;
                for (auto i = 0uz; i < lines; i++) {
                    const auto left = spectra[granule][0][i];
                    const auto right = spectra[granule][1][i];
                    mid_side[granule][0][i] = (left + right) * std::numbers::sqrt2_v<float> / 2;
                    mid_side[granule][1][i] = (left - right) * std::numbers::sqrt2_v<float> / 2;
                }
                for (auto i = 0uz; i < bands.size(); i++) {
                    joint_limits[granule][i] = std::min(limits[granule][0][i], limits[granule][1][i]);
                    joint_energies[granule][0][i] = band_energy(mid_side[granule][0], bands[i]);
                    joint_energies[granule][1][i] = band_energy(mid_side[granule][1], bands[i]);
                }
                for (auto channel = 0uz; channel < 2; channel++) {
                    joint_entropies[granule][channel] =
                        entropy(joint_energies[granule][channel], joint_limits[granule], bands);
                    separate += entropies[granule][channel];
                    joint += joint_entropies[granule][channel];
                }
            }
            if (joint < separate) {
                header.mode_extension = 2;
                for (auto granule = 0uz; granule < granules; granule++) {
                    spectra[granule] = mid_side[granule];
                    limits[granule] = {joint_limits[granule], joint_limits[granule]};
                    entropies[granule] = joint_entropies[granule];
                }
            }
        }

        auto weights = std::array<std::array<double, 2>, 2>{};
        auto remaining = 0.0;
        for (auto granule = 0uz; granule < granules; granule++) {
            for (auto channel = 0uz; channel < channels; channel++) {
                weights[granule][channel] = (entropies[granule][channel] + entropy_floor) *
                                            (types[granule] == 2 ? short_weight : 1.0);
                remaining += weights[granule][channel];
            }
        }

        auto available = (static_cast<std::int64_t>(frame_bytes) - 4 - layer3::side_size(header)) * 8;
        auto side = layer3::side_info{};
        auto codes = std::array<std::array<granule_code, 2>, 2>{};
        for (auto granule = 0uz; granule < granules; granule++) {
            const auto& bands = shape_of(granule).bands;
            for (auto channel = 0uz; channel < channels; channel++) {
                const auto share = std::min(weights[granule][channel] / remaining, 1.0);
                remaining -= weights[granule][channel];
                const auto budget = static_cast<std::uint32_t>(std::clamp<std::int64_t>(
                    static_cast<std::int64_t>(static_cast<double>(available) * share), 0, most_granule_bits));

                auto& code = codes[granule][channel];
                code.side.window_switching = types[granule] != 0;
                code.side.block_type = types[granule];
                outer_loop(header, bands, spectra[granule][channel], limits[granule][channel], code, budget);
                const auto lifts =
                    std::ranges::equal(std::span{code.scalefactors}.first(layer3::long_band_count),
                                       layer3::pretab, std::ranges::greater_equal{});
                if (header.version == 1 && !code.side.short_blocks() && lifts) {
                    auto lifted = code;
                    lifted.side.preflag = true;
                    for (auto sfb = 0uz; sfb < layer3::long_band_count; sfb++) {
                        lifted.scalefactors[sfb] =
                            static_cast<std::uint8_t>(lifted.scalefactors[sfb] - layer3::pretab[sfb]);
                    }
                    if (choose_scalefactor_coding(header, lifted) && lifted.part2_bits < code.part2_bits) {
                        code = lifted;
                    }
                }

                code.side.part2_3_length = code.part2_bits + code.part3_bits;
                available -= code.side.part2_3_length;
                side.granules[granule][channel] = code.side;
            }
        }

        into.clear();
        into.reserve(frame_bytes);
        into.append_range(layer3::write_header(header));
        layer3::write_side_info(header, side, into);
        auto bits = detail::bit_writer{into};
        for (auto granule = 0uz; granule < granules; granule++) {
            for (auto channel = 0uz; channel < channels; channel++) {
                write_granule(header, codes[granule][channel], bits);
            }
        }

        bits.align();
        into.resize(frame_bytes);
        return {};
    }
} // namespace rei::media
