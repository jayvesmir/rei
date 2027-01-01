#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <numbers>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/bits.hpp"
#include "rei/media/audio/mp3.hpp"
#include "rei/media/audio/mp3_detail.hpp"
#include "rei/media/detail/targets.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "rei/media/audio/mp3_decoder.cpp"
#include "hwy/foreach_target.h"

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();

namespace rei::media::HWY_NAMESPACE {
    namespace {
        namespace layer3 = detail::layer3;
        namespace portable = hwy::HWY_NAMESPACE;

        using lanes_of_slots = portable::CappedTag<float, 8>;
        using slot_row = std::array<float, layer3::padded_slots>;

        constexpr auto subbands = layer3::subbands;
        constexpr auto subband_lines = layer3::subband_lines;

        template <std::size_t size>
        HWY_ATTR auto cosine_transform(std::array<slot_row, size>& rows,
                                       std::span<const float, subbands> secants) -> void {
            if constexpr (size > 1) {
                constexpr auto half = size / 2;
                const auto tag = lanes_of_slots{};
                auto even = std::array<slot_row, half>{};
                auto odd = std::array<slot_row, half>{};
                for (auto i = 0uz; i < half; i++) {
                    const auto secant = portable::Set(tag, secants[half + i]);
                    for (auto slot = 0uz; slot < subband_lines; slot += portable::Lanes(tag)) {
                        const auto low = portable::LoadU(tag, rows[i].data() + slot);
                        const auto high = portable::LoadU(tag, rows[size - 1 - i].data() + slot);
                        portable::StoreU(portable::Add(low, high), tag, even[i].data() + slot);
                        portable::StoreU(portable::Mul(portable::Sub(low, high), secant), tag,
                                         odd[i].data() + slot);
                    }
                }

                cosine_transform(even, secants);
                cosine_transform(odd, secants);
                for (auto i = 0uz; i < half; i++) {
                    rows[2 * i] = even[i];
                    rows[(2 * i) + 1] = odd[i];
                }
                for (auto i = 0uz; i + 1 < half; i++) {
                    for (auto slot = 0uz; slot < subband_lines; slot += portable::Lanes(tag)) {
                        const auto first = portable::LoadU(tag, odd[i].data() + slot);
                        const auto second = portable::LoadU(tag, odd[i + 1].data() + slot);
                        portable::StoreU(portable::Add(first, second), tag, rows[(2 * i) + 1].data() + slot);
                    }
                }
            }
        }

        HWY_ATTR auto synthesize(const layer3::synthesis_tables& made, layer3::synthesis_history& past,
                                 std::span<const float, layer3::granule_lines> hybrid, std::span<float> into,
                                 std::size_t stride) -> void {
            const auto tag = lanes_of_slots{};
            auto rows = std::array<slot_row, subbands>{};
            for (auto band = 0uz; band < subbands; band++) {
                std::ranges::copy(hybrid.subspan(band * subband_lines, subband_lines), rows[band].begin());
            }

            cosine_transform(rows, made.secants);
            for (auto i = 0uz; i < subbands; i++) {
                std::ranges::copy(rows[i], past[i].begin() + layer3::kept_slots);
            }
            for (auto i = 0uz; i < subbands; i++) {
                const auto& tap = made.taps[i];
                const auto even = std::span{past[tap.even_row]};
                const auto odd = std::span{past[tap.odd_row]};
                auto sums = slot_row{};
                for (auto slot = 0uz; slot < subband_lines; slot += portable::Lanes(tag)) {
                    auto sum = portable::Zero(tag);
                    for (auto k = 0uz; k < tap.even_weights.size(); k++) {
                        const auto from = layer3::kept_slots + slot - (2 * k);
                        sum = portable::MulAdd(portable::LoadU(tag, even.data() + from),
                                               portable::Set(tag, tap.even_weights[k]), sum);
                        sum = portable::MulAdd(portable::LoadU(tag, odd.data() + from - 1),
                                               portable::Set(tag, tap.odd_weights[k]), sum);
                    }

                    portable::StoreU(sum, tag, sums.data() + slot);
                }
                for (auto slot = 0uz; slot < subband_lines; slot++) {
                    into[((slot * subbands) + i) * stride] = sums[slot];
                }
            }
            for (auto& row : past) {
                std::ranges::copy(std::span{row}.subspan(subband_lines, layer3::kept_slots), row.begin());
            }
        }
    } // namespace
} // namespace rei::media::HWY_NAMESPACE

HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace rei::media {
    namespace {
        namespace layer3 = detail::layer3;

        HWY_EXPORT(synthesize);

        constexpr auto lines = layer3::granule_lines;
        constexpr auto subbands = layer3::subbands;
        constexpr auto subband_lines = layer3::subband_lines;
        constexpr auto most_kept = 4'096uz;
        constexpr auto largest_value = 8'206uz;
        constexpr auto half_block = subband_lines / 2;

        struct lookup_entry {
            std::uint16_t value;
            std::uint8_t length;
            std::uint8_t width;
        };

        class huffman_lookup {
          private:
            std::vector<lookup_entry> m_entries;
            std::uint32_t m_primary{};

            [[nodiscard]] static auto _value(std::size_t index, std::uint32_t size) noexcept
                -> std::uint16_t {
                return static_cast<std::uint16_t>(size == 0 ? index : ((index / size) << 4) | (index % size));
            }

          public:
            huffman_lookup() = default;

            huffman_lookup(std::span<const layer3::huffman_code> codes, std::uint32_t size) {
                const auto longest = std::ranges::max(codes, {}, &layer3::huffman_code::length).length;
                m_primary = std::min<std::uint32_t>(longest, 8);
                m_entries.resize(std::size_t{1} << m_primary);

                auto deferred = std::vector<std::vector<std::size_t>>(m_entries.size());
                for (auto i = 0uz; i < codes.size(); i++) {
                    const auto& code = codes[i];
                    if (code.length > m_primary) {
                        deferred[code.code >> (code.length - m_primary)].push_back(i);
                        continue;
                    }

                    const auto first = std::size_t{code.code} << (m_primary - code.length);
                    std::fill_n(m_entries.begin() + static_cast<std::ptrdiff_t>(first),
                                std::size_t{1} << (m_primary - code.length),
                                lookup_entry{
                                    .value = _value(i, size),
                                    .length = code.length,
                                    .width = 0,
                                });
                }

                for (auto prefix = 0uz; prefix < deferred.size(); prefix++) {
                    if (deferred[prefix].empty()) {
                        continue;
                    }

                    auto width = std::uint32_t{};
                    for (const auto i : deferred[prefix]) {
                        width = std::max<std::uint32_t>(width, codes[i].length - m_primary);
                    }

                    const auto offset = m_entries.size();
                    m_entries[prefix] = {
                        .value = static_cast<std::uint16_t>(offset),
                        .length = 0,
                        .width = static_cast<std::uint8_t>(width),
                    };
                    m_entries.resize(offset + (std::size_t{1} << width));
                    for (const auto i : deferred[prefix]) {
                        const auto rest = codes[i].length - m_primary;
                        const auto low = codes[i].code & ((1U << rest) - 1);
                        std::fill_n(m_entries.begin() +
                                        static_cast<std::ptrdiff_t>(offset + (low << (width - rest))),
                                    std::size_t{1} << (width - rest),
                                    lookup_entry{
                                        .value = _value(i, size),
                                        .length = static_cast<std::uint8_t>(rest),
                                        .width = 0,
                                    });
                    }
                }
            }

            auto decode(detail::fast_bit_reader& bits) const noexcept -> std::uint32_t {
                auto entry = m_entries[bits.peek(m_primary)];
                if (entry.length == 0) {
                    bits.skip(m_primary);
                    entry = m_entries[entry.value + bits.peek(entry.width)];
                }

                bits.skip(entry.length);
                return entry.value;
            }
        };

        struct decoding_tables {
            std::array<huffman_lookup, 32> pairs;
            std::array<huffman_lookup, 2> quads;
            std::array<float, largest_value + 1> powers;
            std::array<std::array<float, half_block>, half_block> long_cosines;
            std::array<float, half_block> long_secants;
            std::array<std::array<float, 36>, 4> long_windows;
            std::array<std::array<float, 6>, 12> short_cosines;
            layer3::synthesis_tables synthesis;
        };

        auto make_tables() -> decoding_tables {
            auto made = decoding_tables{};
            for (auto i = 0uz; i < layer3::pair_tables.size(); i++) {
                if (layer3::pair_tables[i].size != 0) {
                    made.pairs[i] = huffman_lookup{layer3::pair_tables[i].codes, layer3::pair_tables[i].size};
                }
            }
            for (auto i = 0uz; i < made.quads.size(); i++) {
                made.quads[i] = huffman_lookup{layer3::quad_tables[i], 0};
            }
            for (auto i = 0uz; i < made.powers.size(); i++) {
                made.powers[i] = static_cast<float>(std::pow(static_cast<double>(i), 4.0 / 3.0));
            }
            const auto cosine = [](std::size_t numerator, std::size_t denominator) -> double {
                return std::cos(std::numbers::pi * static_cast<double>(numerator) /
                                static_cast<double>(denominator));
            };
            for (auto i = 0uz; i < half_block; i++) {
                made.long_secants[i] = static_cast<float>(0.5 / cosine((2 * i) + 1, 36));
                for (auto k = 0uz; k < half_block; k++) {
                    made.long_cosines[i][k] = static_cast<float>(cosine(k * ((2 * i) + 1), 18));
                }
            }
            for (auto type = 0uz; type < made.long_windows.size(); type++) {
                const auto& window = layer3::transforms().block_windows[type];
                for (auto i = 0uz; i < half_block; i++) {
                    const auto inner = 0.5 / cosine((2 * (half_block + i)) + 1, 72);
                    const auto outer = 0.5 / cosine((2 * (half_block - 1 - i)) + 1, 72);
                    made.long_windows[type][i] = static_cast<float>(window[i] * inner);
                    made.long_windows[type][17 - i] = static_cast<float>(-window[17 - i] * inner);
                    made.long_windows[type][18 + i] = static_cast<float>(-window[18 + i] * outer);
                    made.long_windows[type][35 - i] = static_cast<float>(-window[35 - i] * outer);
                }
            }
            for (auto i = 0uz; i < 12; i++) {
                for (auto k = 0uz; k < 6; k++) {
                    made.short_cosines[i][k] = static_cast<float>(std::cos(
                        std::numbers::pi / 24 * static_cast<double>(((2 * i) + 1 + 6) * ((2 * k) + 1))));
                }
            }
            for (auto half = 1uz; half < subbands; half *= 2) {
                for (auto i = 0uz; i < half; i++) {
                    made.synthesis.secants[half + i] =
                        static_cast<float>(0.5 / cosine((2 * i) + 1, 4 * half));
                }
            }
            for (auto i = 0uz; i < subbands; i++) {
                const auto& window = layer3::transforms().synthesis_window;
                auto& tap = made.synthesis.taps[i];
                tap.even_row = i < 16 ? 16 + i : (48 - i) % subbands;
                tap.odd_row = i < 16 ? 16 - i : i - 16;
                for (auto k = 0uz; k < tap.even_weights.size(); k++) {
                    if (i != 16) {
                        tap.even_weights[k] = i < 16 ? window[(64 * k) + i] : -window[(64 * k) + i];
                    }

                    tap.odd_weights[k] = -window[(64 * k) + 32 + i];
                }
            }

            return made;
        }

        auto tables() -> const decoding_tables& {
            static const auto made = make_tables();
            return made;
        }

        auto gain(std::int32_t quarters) noexcept -> float {
            constexpr auto fractions =
                std::to_array<float>({1.0F, 1.18920712F, std::numbers::sqrt2_v<float>, 1.68179283F});
            return std::ldexp(fractions[static_cast<std::size_t>(quarters & 3)], quarters >> 2);
        }

        struct scalefactors {
            std::array<std::uint8_t, layer3::long_band_count> long_values{};
            std::array<std::array<std::uint8_t, 3>, layer3::short_band_count> short_values{};
            std::array<std::uint8_t, layer3::long_band_count> long_limits{};
            std::array<std::uint8_t, layer3::short_band_count> short_limits{};
        };

        struct history {
            std::array<float, lines> overlap{};
            layer3::synthesis_history synthesis{};
        };

        using spectrum = std::array<float, lines>;

        auto read_mpeg1_scalefactors(detail::fast_bit_reader& bits, const layer3::granule& granule,
                                     const std::array<bool, 4>& scfsi, bool second, scalefactors& factors)
            -> void {
            const auto [first_length, second_length] = layer3::slen[granule.scalefac_compress];
            if (granule.short_blocks()) {
                factors.long_values.fill(0);
                if (granule.mixed()) {
                    for (auto band = 0uz; band < 8; band++) {
                        factors.long_values[band] = static_cast<std::uint8_t>(bits.bits(first_length));
                    }
                }
                for (auto band = granule.mixed() ? 3uz : 0uz; band < 12; band++) {
                    for (auto& value : factors.short_values[band]) {
                        value = static_cast<std::uint8_t>(bits.bits(band < 6 ? first_length : second_length));
                    }
                }

                factors.short_values[12] = {};
                return;
            }

            constexpr auto groups = std::to_array<std::size_t>({0, 6, 11, 16, 21});
            for (auto group = 0uz; group < 4; group++) {
                if (second && scfsi[group]) {
                    continue;
                }
                for (auto band = groups[group]; band < groups[group + 1]; band++) {
                    factors.long_values[band] =
                        static_cast<std::uint8_t>(bits.bits(group < 2 ? first_length : second_length));
                }
            }

            factors.long_values[21] = 0;
        }

        auto read_lsf_scalefactors(detail::fast_bit_reader& bits, const layer3::granule& granule,
                                   bool intensity, scalefactors& factors) -> bool {
            const auto choice = layer3::lsf_slen(granule.scalefac_compress, intensity);
            const auto block = !granule.short_blocks() ? 0uz : granule.mixed() ? 2uz : 1uz;
            const auto& counts = layer3::lsf_partitions[choice.partition][block];
            const auto long_part = block == 0 ? layer3::long_band_count : block == 2 ? 6uz : 0uz;

            factors = {};
            auto entry = 0uz;
            for (auto partition = 0uz; partition < 4; partition++) {
                const auto length = choice.slen[partition];
                const auto limit = static_cast<std::uint8_t>((1U << length) - 1);
                for (auto counted = 0uz; counted < counts[partition]; counted++, entry++) {
                    const auto value = static_cast<std::uint8_t>(bits.bits(length));
                    if (entry < long_part) {
                        factors.long_values[entry] = value;
                        factors.long_limits[entry] = limit;
                        continue;
                    }

                    const auto pair = entry - long_part + (block == 2 ? 9 : 0);
                    factors.short_values[pair / 3][pair % 3] = value;
                    factors.short_limits[pair / 3] = limit;
                }
            }

            return choice.preflag;
        }

        auto read_spectrum(detail::fast_bit_reader& bits, std::size_t end, const detail::mp3_header& header,
                           const layer3::granule& granule, std::array<std::int32_t, lines>& values)
            -> std::expected<std::size_t, rei::error> {
            const auto& made = tables();
            const auto regions = layer3::regions_of(header, granule);
            const auto big = std::size_t{granule.big_values} * 2;

            const auto signed_value = [&](std::uint32_t magnitude, std::uint32_t linbits) -> std::int32_t {
                if (magnitude == 15 && linbits != 0) {
                    magnitude += bits.bits(linbits);
                }
                if (magnitude != 0 && bits.flag()) {
                    return -static_cast<std::int32_t>(magnitude);
                }

                return static_cast<std::int32_t>(magnitude);
            };

            values.fill(0);
            auto i = 0uz;
            for (; i < big; i += 2) {
                const auto region = i < regions.first_end ? 0uz : i < regions.second_end ? 1uz : 2uz;
                const auto selected = granule.table_select[region];
                if (selected == 0) {
                    continue;
                }

                const auto& table = layer3::pair_tables[selected];
                if (table.size == 0) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the granule selects Huffman table {}, which doesn't exist", selected),
                    });
                }

                const auto symbol = made.pairs[selected].decode(bits);
                values[i] = signed_value(symbol >> 4, table.linbits);
                values[i + 1] = signed_value(symbol & 15, table.linbits);
            }
            if (bits.position() > end) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the granule's big values run past its Huffman data",
                });
            }

            const auto& quad = made.quads[granule.count1_table ? 1 : 0];
            while (i < lines && bits.position() < end) {
                const auto symbol = quad.decode(bits);
                auto quadruple = std::array<std::int32_t, 4>{};
                for (auto k = 0uz; k < 4; k++) {
                    quadruple[k] = signed_value((symbol >> (3 - k)) & 1, 0);
                }
                if (bits.position() > end) {
                    break;
                }

                const auto count = std::min(4uz, lines - i);
                std::ranges::copy(std::span{quadruple}.first(count),
                                  values.begin() + static_cast<std::ptrdiff_t>(i));
                i += 4;
            }

            return std::min(i, lines);
        }

        auto requantize(const detail::mp3_header& header, const layer3::granule& granule, bool preflag,
                        const scalefactors& factors, const std::array<std::int32_t, lines>& values,
                        std::size_t count, spectrum& into) -> void {
            const auto& powers = tables().powers;
            const auto step = granule.scalefac_scale ? 4 : 2;
            const auto global = static_cast<std::int32_t>(granule.global_gain) - 210;

            into.fill(0.0F);
            const auto fill = [&](std::size_t from, std::size_t until, std::int32_t quarters) -> void {
                const auto factor = gain(quarters);
                for (auto i = from; i < std::min(until, count); i++) {
                    const auto magnitude = powers[static_cast<std::size_t>(std::abs(values[i]))] * factor;
                    into[i] = values[i] < 0 ? -magnitude : magnitude;
                }
            };

            const auto& long_bands = layer3::long_bands[layer3::frequency_index(header)];
            const auto& short_bands = layer3::short_bands[layer3::frequency_index(header)];
            const auto long_end = !granule.short_blocks() ? lines : granule.mixed() ? 36uz : 0uz;
            for (auto band = 0uz; band < layer3::long_band_count && long_bands[band] < long_end; band++) {
                const auto boost = factors.long_values[band] + (preflag ? layer3::pretab[band] : 0);
                fill(long_bands[band], std::min<std::size_t>(long_bands[band + 1], long_end),
                     global - (step * static_cast<std::int32_t>(boost)));
            }
            if (!granule.short_blocks()) {
                return;
            }

            for (auto band = granule.mixed() ? 3uz : 0uz; band < layer3::short_band_count; band++) {
                const auto width = std::size_t{short_bands[band + 1]} - short_bands[band];
                for (auto window = 0uz; window < 3; window++) {
                    const auto start = (3 * std::size_t{short_bands[band]}) + (window * width);
                    fill(start, start + width,
                         global - (8 * granule.subblock_gain[window]) -
                             (step * static_cast<std::int32_t>(factors.short_values[band][window])));
                }
            }
        }

        struct intensity_ratios {
            float left;
            float right;
        };

        auto ratios(const detail::mp3_header& header, const layer3::granule& granule, std::uint32_t position)
            -> intensity_ratios {
            if (header.version == 1) {
                if (position == 6) {
                    return {.left = 1.0F, .right = 0.0F};
                }

                const auto tangent = std::tan(static_cast<double>(position) * std::numbers::pi / 12);
                return {
                    .left = static_cast<float>(tangent / (1 + tangent)),
                    .right = static_cast<float>(1 / (1 + tangent)),
                };
            }

            const auto base =
                (granule.scalefac_compress & 1) != 0 ? std::numbers::sqrt2 / 2 : std::pow(2.0, -0.25);
            if (position == 0) {
                return {.left = 1.0F, .right = 1.0F};
            }
            if (position % 2 == 1) {
                return {.left = static_cast<float>(std::pow(base, (position + 1) / 2)), .right = 1.0F};
            }

            return {.left = 1.0F, .right = static_cast<float>(std::pow(base, position / 2))};
        }

        auto apply_intensity(const detail::mp3_header& header, const layer3::granule& granule,
                             const scalefactors& factors, std::array<spectrum, 2>& spectra,
                             std::array<bool, lines>& processed) -> void {
            auto& left = spectra[0];
            auto& right = spectra[1];
            const auto first = header.version == 1;
            const auto& long_bands = layer3::long_bands[layer3::frequency_index(header)];
            const auto& short_bands = layer3::short_bands[layer3::frequency_index(header)];

            const auto apply = [&](std::size_t from, std::size_t until, std::uint32_t position,
                                   std::uint32_t limit) -> void {
                if (first ? position >= 7 : position == limit) {
                    return;
                }

                const auto [to_left, to_right] = ratios(header, granule, position);
                for (auto i = from; i < until; i++) {
                    const auto value = left[i];
                    left[i] = value * to_left;
                    right[i] = value * to_right;
                    processed[i] = true;
                }
            };

            const auto silent = [&](std::size_t from, std::size_t until) -> bool {
                return std::all_of(right.begin() + static_cast<std::ptrdiff_t>(from),
                                   right.begin() + static_cast<std::ptrdiff_t>(until),
                                   [](float value) -> bool { return value == 0.0F; });
            };

            const auto long_part = [&](std::size_t end) -> void {
                auto start = 0uz;
                for (auto band = 0uz; band < layer3::long_band_count && long_bands[band] < end; band++) {
                    if (!silent(long_bands[band], std::min<std::size_t>(long_bands[band + 1], end))) {
                        start = band + 1;
                    }
                }
                for (auto band = start; band < layer3::long_band_count && long_bands[band] < end; band++) {
                    const auto source = std::min(band, layer3::long_band_count - 2);
                    if (source != band && start > source) {
                        continue;
                    }

                    apply(long_bands[band], std::min<std::size_t>(long_bands[band + 1], end),
                          factors.long_values[source], factors.long_limits[source]);
                }
            };

            if (!granule.short_blocks()) {
                long_part(lines);
                return;
            }

            const auto lowest = granule.mixed() ? 3uz : 0uz;
            auto any_short = false;
            for (auto window = 0uz; window < 3; window++) {
                auto start = lowest;
                for (auto band = lowest; band < layer3::short_band_count; band++) {
                    const auto width = std::size_t{short_bands[band + 1]} - short_bands[band];
                    const auto from = (3 * std::size_t{short_bands[band]}) + (window * width);
                    if (!silent(from, from + width)) {
                        start = band + 1;
                        any_short = true;
                    }
                }
                for (auto band = start; band < layer3::short_band_count; band++) {
                    const auto width = std::size_t{short_bands[band + 1]} - short_bands[band];
                    const auto from = (3 * std::size_t{short_bands[band]}) + (window * width);
                    const auto source = std::min(band, layer3::short_band_count - 2);
                    if (source != band && start > source) {
                        continue;
                    }

                    apply(from, from + width, factors.short_values[source][window],
                          factors.short_limits[source]);
                }
            }
            if (granule.mixed() && !any_short) {
                long_part(36);
            }
        }

        auto apply_stereo(const detail::mp3_header& header, const layer3::granule& right_granule,
                          const scalefactors& right_factors, std::array<spectrum, 2>& spectra) -> void {
            auto processed = std::array<bool, lines>{};
            if ((header.mode_extension & 1) != 0) {
                apply_intensity(header, right_granule, right_factors, spectra, processed);
            }
            if ((header.mode_extension & 2) == 0) {
                return;
            }

            constexpr auto half = std::numbers::sqrt2_v<float> / 2;
            for (auto i = 0uz; i < lines; i++) {
                if (!processed[i]) {
                    const auto middle = spectra[0][i];
                    const auto side = spectra[1][i];
                    spectra[0][i] = (middle + side) * half;
                    spectra[1][i] = (middle - side) * half;
                }
            }
        }

        auto reorder(const detail::mp3_header& header, const layer3::granule& granule, spectrum& values)
            -> void {
            const auto& short_bands = layer3::short_bands[layer3::frequency_index(header)];
            const auto lowest = granule.mixed() ? 3uz : 0uz;
            auto copy = values;
            for (auto band = lowest; band < layer3::short_band_count; band++) {
                const auto width = std::size_t{short_bands[band + 1]} - short_bands[band];
                for (auto window = 0uz; window < 3; window++) {
                    for (auto k = 0uz; k < width; k++) {
                        const auto frequency = short_bands[band] + k;
                        const auto from = (3 * std::size_t{short_bands[band]}) + (window * width) + k;
                        values[((frequency / 6) * subband_lines) + (window * 6) + (frequency % 6)] =
                            copy[from];
                    }
                }
            }
        }

        auto reduce_aliasing(std::size_t boundaries, spectrum& values) -> void {
            const auto& made = layer3::transforms();
            for (auto boundary = 1uz; boundary <= boundaries; boundary++) {
                for (auto i = 0uz; i < 8; i++) {
                    const auto below = (boundary * subband_lines) - 1 - i;
                    const auto above = (boundary * subband_lines) + i;
                    const auto lower = values[below];
                    const auto upper = values[above];
                    values[below] = (lower * made.alias_cs[i]) - (upper * made.alias_ca[i]);
                    values[above] = (upper * made.alias_cs[i]) + (lower * made.alias_ca[i]);
                }
            }
        }

        auto half_transform(const decoding_tables& made, const std::array<float, half_block>& input)
            -> std::array<float, half_block> {
            auto output = std::array<float, half_block>{};
            for (auto i = 0uz; i <= half_block / 2; i++) {
                const auto& cosines = made.long_cosines[i];
                auto even = input[0];
                auto odd = 0.0F;
                for (auto k = 1uz; k < half_block; k += 2) {
                    odd += input[k] * cosines[k];
                    even += input[k + 1] * cosines[k + 1];
                }

                output[half_block - 1 - i] = even - odd;
                output[i] = even + odd;
            }

            return output;
        }

        auto long_transform(const decoding_tables& made, std::span<const float> input,
                            const std::array<float, 36>& window) -> std::array<float, 36> {
            auto even = std::array<float, half_block>{input[0]};
            auto odd = std::array<float, half_block>{input[0] + input[1]};
            for (auto i = 1uz; i < half_block; i++) {
                const auto before = input[(2 * i) - 1] + input[(2 * i) - 2];
                even[i] = input[2 * i] + input[(2 * i) - 1];
                odd[i] = input[(2 * i) + 1] + input[2 * i] + before;
            }

            even = half_transform(made, even);
            odd = half_transform(made, odd);

            auto shaped = std::array<float, 36>{};
            for (auto i = 0uz; i < half_block; i++) {
                const auto turned = half_block - 1 - i;
                const auto inner = even[turned] - (odd[turned] * made.long_secants[turned]);
                const auto outer = even[turned] + (odd[turned] * made.long_secants[turned]);
                shaped[i] = inner * window[i];
                shaped[17 - i] = inner * window[17 - i];
                shaped[18 + i] = outer * window[18 + i];
                shaped[35 - i] = outer * window[35 - i];
            }

            return shaped;
        }

        auto transform(const layer3::granule& granule, const spectrum& values, std::size_t count,
                       history& past, spectrum& into) -> void {
            const auto& made = tables();
            const auto& shapes = layer3::transforms();
            const auto active =
                granule.short_blocks() ? subbands : std::min(subbands, (count + 17) / subband_lines);
            for (auto band = 0uz; band < subbands; band++) {
                const auto input = std::span{values}.subspan(band * subband_lines, subband_lines);
                auto overlap = std::span{past.overlap}.subspan(band * subband_lines, subband_lines);
                auto out = std::span{into}.subspan(band * subband_lines, subband_lines);
                auto shaped = std::array<float, 36>{};

                if (band >= active) {
                    std::ranges::copy(overlap, out.begin());
                    std::ranges::fill(overlap, 0.0F);
                } else if (granule.short_blocks() && (!granule.mixed() || band >= 2)) {
                    for (auto window = 0uz; window < 3; window++) {
                        for (auto i = 0uz; i < 12; i++) {
                            auto sum = 0.0F;
                            for (auto k = 0uz; k < 6; k++) {
                                sum += input[(window * 6) + k] * made.short_cosines[i][k];
                            }

                            shaped[6 + (window * 6) + i] += sum * shapes.short_window[i];
                        }
                    }
                } else {
                    const auto type = granule.window_switching && (!granule.mixed_block || band >= 2)
                                          ? granule.block_type
                                          : 0;
                    shaped = long_transform(made, input, made.long_windows[type]);
                }
                if (band < active) {
                    for (auto i = 0uz; i < subband_lines; i++) {
                        out[i] = shaped[i] + overlap[i];
                        overlap[i] = shaped[subband_lines + i];
                    }
                }
                if (band % 2 == 1) {
                    for (auto i = 1uz; i < subband_lines; i += 2) {
                        out[i] = -out[i];
                    }
                }
            }
        }
    } // namespace

    struct mp3::decoder::state {
        std::uint32_t rate;
        std::uint32_t channels;
        std::vector<std::byte> reservoir{};
        std::vector<std::byte> main{};
        std::array<history, 2> past{};
        std::array<scalefactors, 2> factors{};
        std::array<spectrum, 2> spectra{};
        std::array<std::size_t, 2> counts{};
        std::array<std::int32_t, lines> values{};
        spectrum hybrid{};
    };

    mp3::decoder::decoder(std::unique_ptr<decoder::state> state) noexcept : m_state(std::move(state)) {}

    mp3::decoder::decoder(decoder&& other) noexcept = default;

    auto mp3::decoder::operator=(decoder&& other) noexcept -> decoder& = default;

    mp3::decoder::~decoder() = default;

    auto mp3::decoder::make(const media::audio_stream& stream) -> std::expected<decoder, rei::error> {
        if (stream.codec == "mp1" || stream.codec == "mp2") {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("MPEG audio layer {} is copied, not decoded", stream.codec == "mp1" ? "I" : "II"),
            });
        }
        if (stream.codec != "mp3") {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the MP3 decoder can't decode {}", stream.codec),
            });
        }
        if (stream.sound.channels.count < 1 || stream.sound.channels.count > 2) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("MP3 has one or two channels, not {}", stream.sound.channels.count),
            });
        }
        if (std::ranges::find(layer3::rates, stream.sound.rate) == layer3::rates.end()) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("MP3 has no sample rate of {} Hz", stream.sound.rate),
            });
        }

        static_cast<void>(tables());
        return decoder{std::make_unique<decoder::state>(
            decoder::state{.rate = stream.sound.rate, .channels = stream.sound.channels.count})};
    }

    auto mp3::decoder::decode(std::span<const std::byte> data, std::vector<float>& into)
        -> std::expected<void, rei::error> {
        auto& state = *m_state;
        const auto header = detail::read_mp3_header(data);
        if (!header) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the packet doesn't start with an MPEG audio frame header",
            });
        }
        if (header->layer != 3) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the packet is MPEG audio layer {}, and only layer III is decoded",
                            header->layer == 1 ? "I" : "II"),
            });
        }
        if (header->rate != state.rate || header->channels != state.channels) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the stream changes from {} Hz and {} channels to {} Hz and {}", state.rate,
                            state.channels, header->rate, header->channels),
            });
        }

        const auto end = header->size == 0 ? data.size() : std::size_t{header->size};
        if (data.size() < end || data.size() < layer3::data_offset(*header)) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("the packet holds {} bytes of a {}-byte frame", data.size(),
                            std::max<std::size_t>(end, layer3::data_offset(*header))),
            });
        }

        const auto side_start = 4uz + (header->checksum ? 2 : 0);
        if (header->checksum) {
            auto covered = std::vector<std::byte>{data[2], data[3]};
            covered.append_range(data.subspan(side_start, layer3::side_size(*header)));
            const auto stored = static_cast<std::uint16_t>((std::to_integer<std::uint32_t>(data[4]) << 8) |
                                                           std::to_integer<std::uint32_t>(data[5]));
            if (layer3::checksum(covered) != stored) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the frame's checksum doesn't match its side information",
                });
            }
        }

        const auto side =
            layer3::read_side_info(*header, data.subspan(side_start, layer3::side_size(*header)));
        if (!side) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the frame's side information has a reserved block type or too many big values",
            });
        }

        const auto own = data.subspan(layer3::data_offset(*header), end - layer3::data_offset(*header));
        const auto lost = side->main_data_begin > state.reservoir.size();
        state.main.clear();
        if (!lost) {
            state.main.append_range(std::span{state.reservoir}.last(side->main_data_begin));
            state.main.append_range(own);
        }

        state.reservoir.append_range(own);
        if (state.reservoir.size() > most_kept) {
            state.reservoir.erase(state.reservoir.begin(),
                                  state.reservoir.end() - static_cast<std::ptrdiff_t>(most_kept));
        }

        const auto channels = std::size_t{header->channels};
        auto needed = 0uz;
        for (auto granule = 0uz; granule < layer3::granules(*header); granule++) {
            for (auto channel = 0uz; channel < channels; channel++) {
                needed += side->granules[granule][channel].part2_3_length;
            }
        }
        if (!lost && needed > state.main.size() * 8) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the frame's main data needs {} bits, and {} are there", needed,
                            state.main.size() * 8),
            });
        }

        into.assign(std::size_t{header->samples} * channels, 0.0F);
        auto offset = 0uz;
        for (auto index = 0uz; index < layer3::granules(*header); index++) {
            const auto& granules = side->granules[index];
            for (auto channel = 0uz; channel < channels; channel++) {
                const auto& granule = granules[channel];
                if (lost) {
                    state.spectra[channel].fill(0.0F);
                    state.counts[channel] = 0;
                    continue;
                }
                if (granule.mixed() && header->rate == 8'000) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        "mixed blocks at 8 kHz have no defined layout",
                    });
                }

                auto bits = detail::fast_bit_reader{std::span{state.main}.subspan(offset / 8)};
                bits.skip(static_cast<std::uint32_t>(offset % 8));
                auto& factors = state.factors[channel];
                auto preflag = granule.preflag;
                if (header->version == 1) {
                    read_mpeg1_scalefactors(bits, granule, side->scfsi[channel], index == 1, factors);
                } else {
                    const auto intensity =
                        header->mode == 1 && (header->mode_extension & 1) != 0 && channel == 1;
                    preflag = read_lsf_scalefactors(bits, granule, intensity, factors);
                }

                const auto count = read_spectrum(bits, (offset % 8) + granule.part2_3_length, *header,
                                                 granule, state.values);
                if (!count) {
                    return std::unexpected(count.error());
                }

                requantize(*header, granule, preflag, factors, state.values, *count, state.spectra[channel]);
                state.counts[channel] = *count;
                offset += granule.part2_3_length;
            }

            if (channels == 2 && header->mode == 1 && header->mode_extension != 0 && !lost) {
                apply_stereo(*header, granules[1], state.factors[1], state.spectra);
                state.counts.fill(lines);
            }

            for (auto channel = 0uz; channel < channels; channel++) {
                const auto& granule = granules[channel];
                auto& values = state.spectra[channel];
                auto count = state.counts[channel];
                if (granule.short_blocks()) {
                    reorder(*header, granule, values);
                    reduce_aliasing(granule.mixed() ? 1 : 0, values);
                } else {
                    const auto boundaries =
                        std::min(subbands - 1, ((count + 8 + subband_lines - 1) / subband_lines) - 1);
                    reduce_aliasing(boundaries, values);
                    count = boundaries == 0 ? count : std::max(count, (boundaries * subband_lines) + 8);
                }

                transform(granule, values, count, state.past[channel], state.hybrid);
                HWY_DYNAMIC_DISPATCH(synthesize)(
                    tables().synthesis, state.past[channel].synthesis, state.hybrid,
                    std::span{into}.subspan((index * lines * channels) + channel), channels);
            }
        }

        return {};
    }

    auto mp3::decoder::reset() noexcept -> void {
        auto& state = *m_state;
        state.reservoir.clear();
        state.past = {};
        state.factors = {};
    }
} // namespace rei::media
#endif
