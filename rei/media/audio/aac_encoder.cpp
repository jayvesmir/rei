#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/aac.hpp"
#include "rei/media/audio/aac_tables.hpp"
#include "rei/media/audio/aac_transform.hpp"
#include "rei/media/audio/bits.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        using element = detail::aac_element;

        enum class sequence : std::uint8_t { only_long, long_start, eight_short, long_stop };

        constexpr auto frame_length = 1'024uz;
        constexpr auto short_length = 128uz;
        constexpr auto most_windows = 8uz;
        constexpr auto most_bands = 64uz;
        constexpr auto history_length = 3uz * frame_length;
        constexpr auto short_start = 448uz;
        constexpr auto encoder_priming = media::ticks{2'048};
        constexpr auto input_scale = 65'536.0;
        constexpr auto channel_buffer = 6'144.0;
        constexpr auto most_scale = 255;
        constexpr auto most_difference = 60;
        constexpr auto rounding = 0.4054f;
        constexpr auto unusable = std::uint32_t{1} << 30;
        constexpr auto search_steps = 8;
        constexpr auto lowest_offset = -40.0;
        constexpr auto highest_offset = 60.0;
        constexpr auto segment_count = 8uz;
        constexpr auto segment_length = 128uz;
        constexpr auto segment_start = 1'536uz;
        constexpr auto attack_ratio = 10.0f;
        constexpr auto attack_floor = 1e-6f;
        constexpr auto decay_ratio = 100.0f;
        constexpr auto group_ratio = 4.0f;
        constexpr auto tonal_offset = 18.0;
        constexpr auto noise_offset = 6.0;
        constexpr auto rising_slope = 15.0;
        constexpr auto falling_slope = 27.0;
        constexpr auto echo_ratio = 4.0f;
        constexpr auto premask_ratio = 0.01f;
        constexpr auto tns_order = 12uz;
        constexpr auto tns_steps = 8L;
        constexpr auto tns_gain = 2.0;
        constexpr auto tns_from = 1'400.0;
        constexpr auto full_scale_level = 96.0;
        constexpr auto flat_above = 15'000.0;
        constexpr auto effects_cutoff = 250.0;
        constexpr auto noise_flatness = -2.5;
        constexpr auto flatness_span = 20.0;
        constexpr auto steady_fullness = 0.5;
        constexpr auto offset_swing = 12.0;
        constexpr auto level_smoothing = 0.15;
        constexpr auto balance_step = 2.0;
        constexpr auto width_exponent = 0.75;
        constexpr auto keep_span = 4uz;
        constexpr auto short_fill = 7uz;
        constexpr auto escaped_fill_header = 15uz;
        constexpr auto escaped_fill = escaped_fill_header + (8 * 15);
        constexpr auto most_short_fill = 14uz;
        constexpr auto longest_fill = 269uz;
        constexpr auto loudest = 10'000.0f;

        constexpr auto front_left = 0x1U;
        constexpr auto front_right = 0x2U;
        constexpr auto front_center = 0x4U;
        constexpr auto low_frequency = 0x8U;
        constexpr auto back_left = 0x10U;
        constexpr auto back_right = 0x20U;
        constexpr auto front_left_center = 0x40U;
        constexpr auto front_right_center = 0x80U;
        constexpr auto back_center = 0x100U;
        constexpr auto side_left = 0x200U;
        constexpr auto side_right = 0x400U;
        constexpr auto placeable = 0x7ffU;

        struct element_plan {
            element kind;
            std::uint8_t tag;
            std::array<std::size_t, 2> inputs;
        };

        struct channel_plan {
            std::vector<element_plan> elements;
            std::array<std::size_t, 3> placed;
            std::uint32_t configuration;
        };

        struct band_model {
            std::vector<std::uint16_t> offsets;
            std::size_t coded;
            std::vector<float> quiet;
            std::vector<float> spreading;
            std::vector<float> weights;
        };

        struct window_info {
            sequence order{sequence::only_long};
            std::size_t groups{1};
            std::array<std::size_t, most_windows> group_lengths{1};
            std::size_t max_bands{};

            [[nodiscard]] auto short_windows() const noexcept -> bool {
                return order == sequence::eight_short;
            }
        };

        struct channel_memory {
            std::vector<float> history = std::vector<float>(history_length);
            std::array<float, segment_count> segments{};
            std::vector<float> thresholds;
            sequence order{sequence::only_long};
            bool attack{};
        };

        struct pair_coding {
            bool common{};
            std::uint32_t mask{};
            std::array<std::uint8_t, most_windows * most_bands> joints{};
        };

        struct tns_filter {
            std::uint32_t length{};
            std::uint32_t order{};
            std::array<std::int32_t, tns_order> indices{};
        };

        struct coded_channel {
            std::optional<tns_filter> tns;
            window_info window;
            std::array<float, frame_length> spectrum{};
            std::array<float, short_length> lead{};
            std::array<float, frame_length> values{};
            std::array<float, frame_length> magnitudes{};
            std::array<float, frame_length> roots{};
            std::array<std::int32_t, frame_length> quantities{};
            std::array<float, most_windows * most_bands> energies{};
            std::array<float, most_windows * most_bands> thresholds{};
            std::array<std::int32_t, most_windows * most_bands> scales{};
            std::array<std::uint8_t, most_windows * most_bands> books{};
            std::array<float, most_windows> window_energies{};
        };

        struct quantizer_tables {
            std::array<float, most_scale + 1> steps;
            std::array<float, most_scale + 1> gains;
            std::vector<float> powers;
            std::array<std::uint32_t, detail::aac_escape_book + 1> zero_lengths;
        };

        auto tables() -> const quantizer_tables& {
            static const auto made = [] -> quantizer_tables {
                auto built = quantizer_tables{
                    .steps = {},
                    .gains = {},
                    .powers = std::vector<float>(detail::aac_largest_quantity + 1),
                    .zero_lengths = {},
                };
                for (auto scale = 0uz; scale < built.steps.size(); scale++) {
                    const auto exponent = static_cast<double>(scale) - detail::aac_scalefactor_offset;
                    built.steps[scale] = static_cast<float>(std::exp2(-0.1875 * exponent));
                    built.gains[scale] = static_cast<float>(std::exp2(0.25 * exponent));
                }
                for (auto i = 0uz; i < built.powers.size(); i++) {
                    built.powers[i] = static_cast<float>(std::pow(static_cast<double>(i), 4.0 / 3.0));
                }
                for (auto book = 1U; book <= detail::aac_escape_book; book++) {
                    const auto& codebook = detail::aac_codebook_of(book);
                    auto zero = 0;
                    for (auto i = 0U; i < codebook.dimension && codebook.sign; i++) {
                        zero = (zero * ((2 * codebook.largest) + 1)) + codebook.largest;
                    }

                    built.zero_lengths[book] = codebook.codes[static_cast<std::size_t>(zero)].length;
                }

                return built;
            }();

            return made;
        }

        auto bark(double frequency) -> double {
            return (13.0 * std::atan(0.00076 * frequency)) +
                   (3.5 * std::atan(std::pow(frequency / 7'500.0, 2.0)));
        }

        auto critical_width(double frequency) -> double {
            const auto kilohertz = frequency / 1'000.0;
            return 25.0 + (75.0 * std::pow(1.0 + (1.4 * kilohertz * kilohertz), 0.69));
        }

        auto quiet_level(double frequency) -> double {
            const auto kilohertz = std::clamp(frequency, 20.0, flat_above) / 1'000.0;
            return (3.64 * std::pow(kilohertz, -0.8)) -
                   (6.5 * std::exp(-0.6 * std::pow(kilohertz - 3.3, 2.0))) +
                   (0.001 * std::pow(kilohertz, 4.0)) - full_scale_level;
        }

        auto model_of(std::span<const std::uint16_t> offsets, std::size_t length, std::uint32_t rate,
                      double cutoff) -> band_model {
            const auto bands = offsets.size() - 1;
            const auto line_width = static_cast<double>(rate) / (2.0 * static_cast<double>(length));
            const auto tone = input_scale * input_scale * static_cast<double>(length * length) / 4.0;

            auto model = band_model{
                .offsets = {offsets.begin(), offsets.end()},
                .coded = 0,
                .quiet = std::vector<float>(bands),
                .spreading = std::vector<float>(bands * bands),
                .weights = std::vector<float>(bands),
            };
            auto centers = std::vector<double>(bands);
            for (auto band = 0uz; band < bands; band++) {
                if (static_cast<double>(offsets[band]) * line_width < cutoff) {
                    model.coded = band + 1;
                }

                auto quietest = std::numeric_limits<double>::max();
                for (auto line = offsets[band]; line < offsets[band + 1]; line++) {
                    quietest =
                        std::min(quietest, quiet_level((static_cast<double>(line) + 0.5) * line_width));
                }

                model.quiet[band] = static_cast<float>(tone * std::pow(10.0, quietest / 10.0));
                const auto center = 0.5 * static_cast<double>(offsets[band] + offsets[band + 1]) * line_width;
                centers[band] = bark(center);
                model.weights[band] =
                    static_cast<float>(std::pow(critical_width(center) / 100.0, width_exponent));
            }
            for (auto band = 0uz; band < bands; band++) {
                for (auto masker = 0uz; masker < bands; masker++) {
                    const auto distance = centers[band] - centers[masker];
                    const auto level = distance >= 0.0 ? -rising_slope * distance : falling_slope * distance;
                    model.spreading[(band * bands) + masker] =
                        static_cast<float>(std::pow(10.0, level / 10.0));
                }
            }

            return model;
        }

        auto cutoff_of(double bits_per_channel, std::uint32_t rate) -> double {
            constexpr auto points = std::to_array<std::array<double, 2>>({
                {8'000.0, 3'000.0},
                {16'000.0, 5'500.0},
                {24'000.0, 8'000.0},
                {32'000.0, 11'000.0},
                {48'000.0, 14'000.0},
                {64'000.0, 16'500.0},
                {80'000.0, 18'500.0},
                {96'000.0, 20'000.0},
            });

            auto cutoff = points.back()[1];
            if (bits_per_channel <= points.front()[0]) {
                cutoff = points.front()[1];
            }
            for (auto i = 1uz; i < points.size(); i++) {
                const auto [low_rate, low_cutoff] = points[i - 1];
                const auto [high_rate, high_cutoff] = points[i];
                if (bits_per_channel > low_rate && bits_per_channel <= high_rate) {
                    const auto share = (bits_per_channel - low_rate) / (high_rate - low_rate);
                    cutoff = low_cutoff + (share * (high_cutoff - low_cutoff));
                }
            }

            return std::min(cutoff, static_cast<double>(rate) / 2.0);
        }

        auto plan_of(const media::channel_layout& layout) -> std::expected<channel_plan, rei::error> {
            const auto speakers = layout.speakers;
            if (layout.count == 0 || layout.count > 8) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("rei's AAC encoder takes 1 to 8 channels, not {}", layout.count),
                });
            }
            if (speakers == 0 || std::cmp_not_equal(std::popcount(speakers), layout.count) ||
                (speakers & ~placeable) != 0) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("AAC can't place {} channels with speakers 0x{:x}", layout.count, speakers),
                });
            }

            const auto has = [&](std::uint32_t speaker) -> bool { return (speakers & speaker) != 0; };
            for (const auto [left, right] : {
                     std::array{front_left, front_right},
                     std::array{front_left_center, front_right_center},
                     std::array{side_left, side_right},
                     std::array{back_left, back_right},
                 }) {
                if (has(left) != has(right)) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("AAC carries speakers 0x{:x} and 0x{:x} only as a pair, and "
                                    "the layout 0x{:x} has one of them",
                                    left, right, speakers),
                    });
                }
            }
            if (has(front_left_center) && !has(front_left)) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("AAC can't place front center left and right without front "
                                "left and right (speakers 0x{:x})",
                                speakers),
                });
            }

            const auto input = [&](std::uint32_t speaker) -> std::size_t {
                return static_cast<std::size_t>(std::popcount(speakers & (speaker - 1)));
            };
            auto plan = channel_plan{.elements = {}, .placed = {}, .configuration = 0};
            auto singles = std::uint8_t{0};
            auto pairs = std::uint8_t{0};
            const auto single = [&](std::uint32_t speaker) -> void {
                plan.elements.push_back(
                    {.kind = element::single, .tag = singles, .inputs = {input(speaker), 0}});
                singles++;
            };
            const auto pair = [&](std::uint32_t left, std::uint32_t right) -> void {
                plan.elements.push_back(
                    {.kind = element::pair, .tag = pairs, .inputs = {input(left), input(right)}});
                pairs++;
            };

            if (has(front_center)) {
                single(front_center);
            }
            if (has(front_left_center)) {
                pair(front_left_center, front_right_center);
            }
            if (has(front_left)) {
                pair(front_left, front_right);
            }
            plan.placed[0] = plan.elements.size();
            if (has(side_left)) {
                pair(side_left, side_right);
            }
            plan.placed[1] = plan.elements.size() - plan.placed[0];
            if (has(back_left)) {
                pair(back_left, back_right);
            }
            if (has(back_center)) {
                single(back_center);
            }
            plan.placed[2] = plan.elements.size() - plan.placed[0] - plan.placed[1];
            if (has(low_frequency)) {
                plan.elements.push_back(
                    {.kind = element::effects, .tag = 0, .inputs = {input(low_frequency), 0}});
            }

            for (const auto configuration : {1U, 2U, 3U, 4U, 5U, 6U, 11U, 12U}) {
                if (detail::aac_layout(configuration) == layout) {
                    plan.configuration = configuration;
                }
            }

            return plan;
        }

        auto config_of(const channel_plan& plan, std::uint32_t rate_index) -> std::vector<std::byte> {
            auto config = std::vector<std::byte>{};
            auto bits = detail::bit_writer{config};
            bits.bits(2, 5);
            bits.bits(rate_index, 4);
            bits.bits(plan.configuration, 4);
            bits.bits(0, 3);
            if (plan.configuration == 0) {
                const auto effects = plan.elements.size() - plan.placed[0] - plan.placed[1] - plan.placed[2];
                bits.bits(0, 4);
                bits.bits(1, 2);
                bits.bits(rate_index, 4);
                for (const auto count : plan.placed) {
                    bits.bits(static_cast<std::uint32_t>(count), 4);
                }

                bits.bits(static_cast<std::uint32_t>(effects), 2);
                bits.zeros(3 + 4 + 3);
                for (const auto& planned : plan.elements) {
                    if (planned.kind != element::effects) {
                        bits.bits(planned.kind == element::pair ? 1 : 0, 1);
                    }

                    bits.bits(planned.tag, 4);
                }

                bits.align();
                bits.bits(0, 8);
            }

            bits.align();
            return config;
        }

        auto spectral_bits(std::span<const std::int32_t> values, std::uint32_t book) -> std::uint32_t {
            const auto& codebook = detail::aac_codebook_of(book);
            const auto dimension = codebook.dimension;
            const auto base = codebook.sign ? (2 * codebook.largest) + 1 : codebook.largest + 1;

            auto total = 0U;
            for (auto start = 0uz; start < values.size(); start += dimension) {
                auto index = 0;
                for (auto i = 0uz; i < dimension; i++) {
                    const auto value = values[start + i];
                    const auto magnitude = std::abs(value);
                    if (codebook.sign) {
                        index = (index * base) + value + codebook.largest;
                        continue;
                    }

                    index = (index * base) + std::min(magnitude, codebook.largest);
                    if (magnitude != 0) {
                        total++;
                    }
                    if (book == detail::aac_escape_book && magnitude >= 16) {
                        total += (2U * static_cast<std::uint32_t>(
                                           std::bit_width(static_cast<std::uint32_t>(magnitude)))) -
                                 5U;
                    }
                }

                total += codebook.codes[static_cast<std::size_t>(index)].length;
            }

            return total;
        }

        auto write_spectral(detail::bit_writer& bits, std::span<const std::int32_t> values,
                            std::uint32_t book) -> void {
            const auto& codebook = detail::aac_codebook_of(book);
            const auto dimension = codebook.dimension;
            const auto base = codebook.sign ? (2 * codebook.largest) + 1 : codebook.largest + 1;
            for (auto start = 0uz; start < values.size(); start += dimension) {
                const auto tuple = values.subspan(start, dimension);
                auto index = 0;
                for (const auto value : tuple) {
                    index = codebook.sign ? (index * base) + value + codebook.largest
                                          : (index * base) + std::min(std::abs(value), codebook.largest);
                }

                const auto code = codebook.codes[static_cast<std::size_t>(index)];
                bits.bits(code.bits, code.length);
                if (codebook.sign) {
                    continue;
                }

                for (const auto value : tuple) {
                    if (value != 0) {
                        bits.bits(value < 0 ? 1 : 0, 1);
                    }
                }
                if (book != detail::aac_escape_book) {
                    continue;
                }

                for (const auto value : tuple) {
                    const auto magnitude = static_cast<std::uint32_t>(std::abs(value));
                    if (magnitude < 16) {
                        continue;
                    }

                    const auto extra = static_cast<std::uint32_t>(std::bit_width(magnitude)) - 5;
                    bits.bits((1U << extra) - 1, extra);
                    bits.bits(0, 1);
                    bits.bits(magnitude - (1U << (extra + 4)), extra + 4);
                }
            }
        }

        auto write_fill(detail::bit_writer& bits, std::size_t room) -> void {
            while (room >= short_fill) {
                const auto count = room >= escaped_fill
                                       ? std::min(longest_fill, (room - escaped_fill_header) / 8)
                                       : std::min(most_short_fill, (room - short_fill) / 8);
                bits.bits(static_cast<std::uint32_t>(element::fill), 3);
                if (count > most_short_fill) {
                    bits.bits(15, 4);
                    bits.bits(static_cast<std::uint32_t>(count - most_short_fill), 8);
                } else {
                    bits.bits(static_cast<std::uint32_t>(count), 4);
                }
                if (count > 0) {
                    bits.bits(1, 4);
                    bits.bits(0, 4);
                    for (auto i = 1uz; i < count; i++) {
                        bits.bits(0xa5, 8);
                    }
                }

                room -= (count > most_short_fill ? escaped_fill_header : short_fill) + (8 * count);
            }
        }
    } // namespace

    struct aac::encoder::state {
        media::audio_stream stream;
        channel_plan plan;
        band_model long_model;
        band_model short_model;
        band_model effects_model;
        detail::aac_mdct long_transform{frame_length, input_scale};
        detail::aac_mdct short_transform{short_length, input_scale};
        detail::aac_fft fft{2 * frame_length};
        std::vector<float> hann = std::vector<float>(2 * frame_length);
        std::vector<std::complex<float>> fft_data = std::vector<std::complex<float>>(2 * frame_length);
        std::vector<std::complex<float>> fft_scratch = std::vector<std::complex<float>>(2 * frame_length);
        std::vector<float> windowed = std::vector<float>(2 * frame_length);
        std::vector<channel_memory> memories;
        std::vector<coded_channel> coded;
        std::vector<pair_coding> pairs;
        std::vector<std::byte> scratch;
        std::size_t tns_first{};
        std::size_t tns_last{};
        double mean_bits{};
        double reservoir{};
        double reservoir_limit{};
        std::optional<double> level;

        [[nodiscard]] auto model_for(const element_plan& planned, const window_info& window) const
            -> const band_model& {
            if (planned.kind == element::effects) {
                return effects_model;
            }

            return window.short_windows() ? short_model : long_model;
        }

        auto take(std::span<const float> block) -> void {
            const auto channels = memories.size();
            for (auto channel = 0uz; channel < channels; channel++) {
                auto& history = memories[channel].history;
                std::ranges::copy(std::span{history}.subspan(frame_length), history.begin());
                for (auto i = 0uz; i < frame_length; i++) {
                    const auto value = block[(i * channels) + channel];
                    history[(2 * frame_length) + i] =
                        std::isfinite(value) ? std::clamp(value, -loudest, loudest) : 0.0f;
                }
            }
        }

        static auto detect_attack(channel_memory& memory) -> bool {
            auto energies = std::array<float, 2 * segment_count>{};
            std::ranges::copy(memory.segments, energies.begin());
            for (auto segment = 0uz; segment < segment_count; segment++) {
                const auto start = segment_start + (segment * segment_length);
                auto energy = 0.0f;
                for (auto i = start; i < start + segment_length; i++) {
                    const auto high = memory.history[i] - memory.history[i - 1];
                    energy += high * high;
                }

                energies[segment_count + segment] = energy;
            }

            auto attack = false;
            for (auto segment = segment_count; segment < energies.size(); segment++) {
                auto reference = 0.0f;
                for (auto i = segment - segment_count; i < segment; i++) {
                    reference += energies[i];
                }

                reference /= static_cast<float>(segment_count);
                const auto rise =
                    energies[segment] > attack_ratio * reference && energies[segment] > attack_floor;
                const auto fall = energies[segment] * decay_ratio < reference && reference > attack_floor;
                attack = attack || rise || fall;
            }

            std::ranges::copy(std::span{energies}.subspan(segment_count), memory.segments.begin());
            return attack;
        }

        auto transform(const channel_memory& memory, sequence order, coded_channel& channel) -> void {
            const auto long_rise = detail::aac_window(frame_length, 0);
            const auto short_rise = detail::aac_window(short_length, 0);
            const auto& history = memory.history;
            if (order == sequence::eight_short) {
                const auto short_piece = [&](std::size_t start, std::span<float> into) -> void {
                    auto piece = std::array<float, 2 * short_length>{};
                    for (auto i = 0uz; i < short_length; i++) {
                        piece[i] = history[start + i] * short_rise[i];
                        piece[short_length + i] =
                            history[start + short_length + i] * short_rise[short_length - 1 - i];
                    }

                    short_transform.forward(piece, into);
                };

                short_piece(short_start - short_length, channel.lead);
                for (auto slot = 0uz; slot < most_windows; slot++) {
                    short_piece(short_start + (slot * short_length),
                                std::span{channel.spectrum}.subspan(slot * short_length, short_length));
                    auto energy = 0.0f;
                    for (const auto value :
                         std::span{channel.spectrum}.subspan(slot * short_length, short_length)) {
                        energy += value * value;
                    }

                    channel.window_energies[slot] = energy;
                }

                return;
            }

            const auto edge = [&](std::size_t index, bool steep) -> float {
                if (!steep) {
                    return long_rise[index];
                }
                if (index < short_start) {
                    return 0.0f;
                }

                return index < short_start + short_length ? short_rise[index - short_start] : 1.0f;
            };
            for (auto i = 0uz; i < frame_length; i++) {
                windowed[i] = history[i] * edge(i, order == sequence::long_stop);
                windowed[frame_length + i] =
                    history[frame_length + i] * edge(frame_length - 1 - i, order == sequence::long_start);
            }

            long_transform.forward(windowed, channel.spectrum);
        }

        static auto shape_noise(std::size_t first, std::size_t last, const band_model& model,
                                coded_channel& channel) -> void {
            const auto start = std::size_t{model.offsets[first]};
            const auto end = std::size_t{model.offsets[last]};
            auto correlation = std::array<double, tns_order + 1>{};
            for (auto lag = 0uz; lag <= tns_order; lag++) {
                for (auto line = start + lag; line < end; line++) {
                    correlation[lag] += static_cast<double>(channel.values[line]) *
                                        static_cast<double>(channel.values[line - lag]);
                }
            }
            if (correlation[0] <= 0.0) {
                return;
            }

            auto error = correlation[0];
            auto predictor = std::array<double, tns_order + 1>{1.0};
            auto reflections = std::array<double, tns_order>{};
            for (auto degree = 1uz; degree <= tns_order; degree++) {
                auto sum = correlation[degree];
                for (auto i = 1uz; i < degree; i++) {
                    sum += predictor[i] * correlation[degree - i];
                }

                reflections[degree - 1] = -sum / error;
                predictor = step_up(predictor, reflections[degree - 1], degree);
                error *= 1.0 - (reflections[degree - 1] * reflections[degree - 1]);
                if (error <= 0.0) {
                    return;
                }
            }
            if (correlation[0] / error < tns_gain) {
                return;
            }

            auto filter = tns_filter{
                .length = static_cast<std::uint32_t>(model.offsets.size() - 1 - first),
                .order = 0,
                .indices = {},
            };
            for (auto i = 0uz; i < tns_order; i++) {
                const auto index = std::lround(std::asin(reflections[i]) * tns_step(reflections[i]));
                filter.indices[i] = static_cast<std::int32_t>(std::clamp(index, -tns_steps, tns_steps - 1));
                if (filter.indices[i] != 0) {
                    filter.order = static_cast<std::uint32_t>(i + 1);
                }
            }
            if (filter.order == 0) {
                return;
            }

            auto coefficients = std::array<double, tns_order + 1>{1.0};
            for (auto degree = 1uz; degree <= filter.order; degree++) {
                const auto index = static_cast<double>(filter.indices[degree - 1]);
                coefficients = step_up(coefficients, std::sin(index / tns_step(index)), degree);
            }

            auto before = 0.0;
            auto after = 0.0;
            for (auto line = end; line > start; line--) {
                const auto position = line - 1;
                auto value = static_cast<double>(channel.values[position]);
                before += value * value;
                for (auto j = 1uz; j <= filter.order && position >= start + j; j++) {
                    value += coefficients[j] * static_cast<double>(channel.values[position - j]);
                }

                after += value * value;
                channel.values[position] = static_cast<float>(value);
            }
            if (after > 0.0) {
                const auto gain = static_cast<float>(before / after);
                for (auto band = first; band < last; band++) {
                    channel.thresholds[band] /= gain;
                }
            }

            channel.tns = filter;
        }

        static auto step_up(const std::array<double, tns_order + 1>& predictor, double reflection,
                            std::size_t degree) -> std::array<double, tns_order + 1> {
            auto next = predictor;
            for (auto i = 1uz; i < degree; i++) {
                next[i] = predictor[i] + (reflection * predictor[degree - i]);
            }

            next[degree] = reflection;
            return next;
        }

        static auto tns_step(double value) -> double {
            const auto half = static_cast<double>(tns_steps);
            return (value >= 0.0 ? half - 0.5 : half + 0.5) / (std::numbers::pi / 2.0);
        }

        static auto group_windows(std::span<const float> energies, window_info& window) -> void {
            window.groups = 1;
            window.group_lengths = {1};
            for (auto slot = 1uz; slot < most_windows; slot++) {
                const auto ratio = (energies[slot] + 1.0f) / (energies[slot - 1] + 1.0f);
                if (ratio > group_ratio || ratio < 1.0f / group_ratio) {
                    window.group_lengths[window.groups] = 1;
                    window.groups++;
                } else {
                    window.group_lengths[window.groups - 1]++;
                }
            }
        }

        auto tonality(const channel_memory& memory, const band_model& model, std::span<double> into) -> void {
            for (auto i = 0uz; i < 2 * frame_length; i++) {
                fft_data[i] = {memory.history[i] * hann[i], 0.0f};
            }

            fft.transform(fft_data, fft_scratch);
            for (auto band = 0uz; band < model.coded; band++) {
                auto logarithms = 0.0;
                auto sum = 0.0;
                const auto first = model.offsets[band];
                const auto last = model.offsets[band + 1];
                for (auto line = first; line < last; line++) {
                    const auto power = static_cast<double>(std::norm(fft_data[line])) + 1e-9;
                    logarithms += std::log(power);
                    sum += power;
                }

                const auto count = static_cast<double>(last - first);
                const auto flatness = 10.0 * std::log10(std::exp(logarithms / count) / (sum / count));
                into[band] = std::clamp((noise_flatness - flatness) / flatness_span, 0.0, 1.0);
            }
        }

        [[nodiscard]] static auto threshold_of(const band_model& model, std::span<const float> energies,
                                               std::size_t band, double offset) -> float {
            const auto bands = model.offsets.size() - 1;
            auto masking = 0.0f;
            for (auto masker = 0uz; masker < model.coded; masker++) {
                const auto width = static_cast<float>(model.offsets[masker + 1] - model.offsets[masker]);
                masking =
                    std::max(masking, energies[masker] / width * model.spreading[(band * bands) + masker]);
            }

            const auto width = static_cast<float>(model.offsets[band + 1] - model.offsets[band]);
            const auto threshold = width * masking * static_cast<float>(std::pow(10.0, -offset / 10.0));
            return std::max(threshold, model.quiet[band]);
        }

        auto analyse(channel_memory& memory, const band_model& model, const window_info& window,
                     coded_channel& channel) -> void {
            channel.energies.fill(0.0f);
            channel.thresholds.fill(0.0f);
            if (window.short_windows()) {
                const auto band_energies =
                    [&](std::span<const float> spectrum) -> std::array<float, most_bands> {
                    auto energies = std::array<float, most_bands>{};
                    for (auto band = 0uz; band < model.coded; band++) {
                        for (auto line = model.offsets[band]; line < model.offsets[band + 1]; line++) {
                            energies[band] += spectrum[line] * spectrum[line];
                        }
                    }

                    return energies;
                };

                auto earlier = std::array<float, most_bands>{};
                const auto lead = band_energies(channel.lead);
                for (auto band = 0uz; band < model.coded; band++) {
                    earlier[band] = threshold_of(model, lead, band, noise_offset);
                }

                auto first = 0uz;
                for (auto group = 0uz; group < window.groups; group++) {
                    for (auto member = 0uz; member < window.group_lengths[group]; member++) {
                        const auto slot = first + member;
                        const auto energies = band_energies(
                            std::span{channel.spectrum}.subspan(slot * short_length, short_length));
                        for (auto band = 0uz; band < model.coded; band++) {
                            const auto index = (group * most_bands) + band;
                            const auto own = threshold_of(model, energies, band, noise_offset);
                            const auto limit = std::max(own * premask_ratio, echo_ratio * earlier[band]);
                            const auto threshold = std::max(model.quiet[band], std::min(own, limit));
                            earlier[band] = own;
                            channel.energies[index] += energies[band];
                            channel.thresholds[index] =
                                member == 0 ? threshold : std::min(channel.thresholds[index], threshold);
                        }
                    }
                    for (auto band = 0uz; band < model.coded; band++) {
                        channel.thresholds[(group * most_bands) + band] *=
                            static_cast<float>(window.group_lengths[group]);
                    }

                    first += window.group_lengths[group];
                }

                memory.thresholds.clear();
            } else {
                auto tonal = std::array<double, most_bands>{};
                tonality(memory, model, tonal);
                for (auto band = 0uz; band < model.coded; band++) {
                    for (auto line = model.offsets[band]; line < model.offsets[band + 1]; line++) {
                        channel.energies[band] += channel.spectrum[line] * channel.spectrum[line];
                    }
                }

                const auto previous = memory.thresholds.size() == model.coded;
                for (auto band = 0uz; band < model.coded; band++) {
                    const auto offset = (tonal[band] * tonal_offset) + ((1.0 - tonal[band]) * noise_offset);
                    auto threshold = threshold_of(model, channel.energies, band, offset);
                    if (previous) {
                        threshold = std::max(model.quiet[band],
                                             std::min(threshold, echo_ratio * memory.thresholds[band]));
                    }

                    channel.thresholds[band] = threshold;
                }

                memory.thresholds.assign(channel.thresholds.begin(),
                                         channel.thresholds.begin() +
                                             static_cast<std::ptrdiff_t>(model.coded));
            }
        }

        static auto order_lines(const band_model& model, const window_info& window, coded_channel& channel)
            -> void {
            if (!window.short_windows()) {
                channel.values = channel.spectrum;
                return;
            }

            auto position = 0uz;
            auto first = 0uz;
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band + 1 < model.offsets.size(); band++) {
                    for (auto member = 0uz; member < window.group_lengths[group]; member++) {
                        const auto base = (first + member) * short_length;
                        for (auto line = model.offsets[band]; line < model.offsets[band + 1]; line++) {
                            channel.values[position] = channel.spectrum[base + line];
                            position++;
                        }
                    }
                }

                first += window.group_lengths[group];
            }
        }

        static auto band_lines(const band_model& model, const window_info& window, std::size_t group,
                               std::size_t band) -> std::pair<std::size_t, std::size_t> {
            if (!window.short_windows()) {
                return {model.offsets[band], model.offsets[band + 1]};
            }

            auto first = 0uz;
            for (auto earlier = 0uz; earlier < group; earlier++) {
                first += window.group_lengths[earlier];
            }

            const auto length = window.group_lengths[group];
            return {(first * short_length) + (length * model.offsets[band]),
                    (first * short_length) + (length * model.offsets[band + 1])};
        }

        static auto join(const band_model& model, const window_info& window, coded_channel& left,
                         coded_channel& right, std::array<std::uint8_t, most_windows * most_bands>& joint)
            -> void {
            joint.fill(0);
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < model.coded; band++) {
                    const auto index = (group * most_bands) + band;
                    const auto [first, last] = band_lines(model, window, group, band);
                    auto left_energy = 0.0f;
                    auto right_energy = 0.0f;
                    auto middle_energy = 0.0f;
                    auto side_energy = 0.0f;
                    for (auto line = first; line < last; line++) {
                        const auto middle = 0.5f * (left.values[line] + right.values[line]);
                        const auto side = 0.5f * (left.values[line] - right.values[line]);
                        left_energy += left.values[line] * left.values[line];
                        right_energy += right.values[line] * right.values[line];
                        middle_energy += middle * middle;
                        side_energy += side * side;
                    }

                    const auto shared = std::min(left.thresholds[index], right.thresholds[index]);
                    const auto cost = [](float energy, float threshold) -> double {
                        return energy > threshold ? std::log2(static_cast<double>(energy / threshold)) : 0.0;
                    };
                    const auto separate = cost(left_energy, left.thresholds[index]) +
                                          cost(right_energy, right.thresholds[index]);
                    const auto together = cost(middle_energy, shared) + cost(side_energy, shared);
                    if (together >= separate) {
                        continue;
                    }

                    joint[index] = 1;
                    for (auto line = first; line < last; line++) {
                        const auto middle = 0.5f * (left.values[line] + right.values[line]);
                        const auto side = 0.5f * (left.values[line] - right.values[line]);
                        left.values[line] = middle;
                        right.values[line] = side;
                    }

                    left.energies[index] = middle_energy;
                    right.energies[index] = side_energy;
                    left.thresholds[index] = shared;
                    right.thresholds[index] = shared;
                }
            }
        }

        static auto distortion(std::span<const float> values, std::span<const float> magnitudes,
                               std::size_t scale) -> float {
            const auto& all = tables();
            const auto step = all.steps[scale];
            const auto gain = all.gains[scale];
            auto total = 0.0f;
            for (auto i = 0uz; i < values.size(); i++) {
                const auto quantity = std::min(static_cast<std::size_t>((magnitudes[i] * step) + rounding),
                                               static_cast<std::size_t>(detail::aac_largest_quantity));
                const auto error = std::abs(values[i]) - (all.powers[quantity] * gain);
                total += error * error;
            }

            return total;
        }

        static auto quantize_band(std::span<const float> values, std::span<const float> magnitudes,
                                  std::span<std::int32_t> quantities, std::size_t scale) -> bool {
            const auto& all = tables();
            const auto step = all.steps[scale];
            auto any = false;
            for (auto i = 0uz; i < values.size(); i++) {
                const auto quantity = std::min(static_cast<std::int32_t>((magnitudes[i] * step) + rounding),
                                               detail::aac_largest_quantity);
                quantities[i] = values[i] < 0.0f ? -quantity : quantity;
                any = any || quantity != 0;
            }

            return any;
        }

        static auto finest_scale(std::span<const float> magnitudes) -> std::size_t {
            const auto largest = std::ranges::max(magnitudes);
            if (largest <= 0.0f) {
                return 0;
            }

            const auto least =
                100.0 - ((16.0 / 3.0) * std::log2((detail::aac_largest_quantity + 0.5 - rounding) /
                                                  static_cast<double>(largest)));
            return static_cast<std::size_t>(
                std::clamp(std::floor(least) + 1.0, 0.0, static_cast<double>(most_scale)));
        }

        static auto coarsest_scale(std::span<const float> values, std::span<const float> magnitudes,
                                   std::span<const float> roots, float allowed) -> std::size_t {
            const auto finest = finest_scale(magnitudes);
            const auto fits = [&](std::size_t scale) -> bool {
                return distortion(values, magnitudes, scale) <= allowed;
            };

            auto spread = 0.0;
            for (const auto root : roots) {
                spread += root;
            }

            const auto estimate = static_cast<double>(detail::aac_scalefactor_offset) +
                                  ((8.0 / 3.0) * std::log2(27.0 * allowed / (4.0 * spread)));
            const auto scale = static_cast<std::size_t>(std::clamp(
                std::round(estimate), static_cast<double>(finest), static_cast<double>(most_scale)));
            auto low = scale;
            auto high = scale + 1;
            auto step = 1uz;
            if (fits(scale)) {
                while (high <= most_scale && fits(high)) {
                    low = high;
                    step *= 2;
                    high = std::min(low + step, most_scale + 1uz);
                }
            } else {
                high = scale;
                while (true) {
                    if (high == finest) {
                        return finest;
                    }

                    low = high - std::min(step, high - finest);
                    if (fits(low)) {
                        break;
                    }

                    high = low;
                    step *= 2;
                }
            }
            while (high - low > 1) {
                const auto middle = (low + high) / 2;
                if (fits(middle)) {
                    low = middle;
                } else {
                    high = middle;
                }
            }

            return low;
        }

        static auto quantize(const band_model& model, const window_info& window, coded_channel& channel,
                             float factor) -> void {
            channel.quantities.fill(0);
            channel.books.fill(detail::aac_zero_book);
            auto kept = std::optional<std::size_t>{};
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < model.coded; band++) {
                    const auto index = (group * most_bands) + band;
                    const auto allowed = channel.thresholds[index] * factor * model.weights[band];
                    if (channel.energies[index] <= allowed) {
                        continue;
                    }

                    const auto [first, last] = band_lines(model, window, group, band);
                    const auto values = std::span{channel.values}.subspan(first, last - first);
                    const auto magnitudes = std::span{channel.magnitudes}.subspan(first, last - first);
                    auto low = coarsest_scale(values, magnitudes,
                                              std::span{channel.roots}.subspan(first, last - first), allowed);
                    if (kept && *kept < low && *kept + keep_span >= low &&
                        *kept >= finest_scale(magnitudes)) {
                        low = *kept;
                    }
                    channel.scales[index] = static_cast<std::int32_t>(low);
                    if (quantize_band(values, magnitudes,
                                      std::span{channel.quantities}.subspan(first, last - first), low)) {
                        channel.books[index] = 1;
                        kept = low;
                    }
                }
            }

            auto previous = std::optional<std::int32_t>{};
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < model.coded; band++) {
                    const auto index = (group * most_bands) + band;
                    if (channel.books[index] == detail::aac_zero_book) {
                        continue;
                    }
                    if (previous && std::abs(channel.scales[index] - *previous) > most_difference) {
                        channel.scales[index] = std::clamp(channel.scales[index], *previous - most_difference,
                                                           *previous + most_difference);
                        const auto [first, last] = band_lines(model, window, group, band);
                        if (!quantize_band(std::span{channel.values}.subspan(first, last - first),
                                           std::span{channel.magnitudes}.subspan(first, last - first),
                                           std::span{channel.quantities}.subspan(first, last - first),
                                           static_cast<std::size_t>(channel.scales[index]))) {
                            channel.books[index] = detail::aac_zero_book;
                            continue;
                        }
                    }

                    previous = channel.scales[index];
                }
            }
        }

        static auto used_bands(const band_model& model, const window_info& window,
                               const coded_channel& channel) -> std::size_t {
            auto used = 0uz;
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < model.coded; band++) {
                    if (channel.books[(group * most_bands) + band] != detail::aac_zero_book) {
                        used = std::max(used, band + 1);
                    }
                }
            }

            return used;
        }

        static auto choose_books(const band_model& model, const window_info& window, coded_channel& channel)
            -> void {
            const auto header = 4U + (window.short_windows() ? 3U : 5U);
            for (auto group = 0uz; group < window.groups; group++) {
                auto costs =
                    std::vector<std::array<std::uint32_t, detail::aac_escape_book + 1>>(window.max_bands);
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    const auto [first, last] = band_lines(model, window, group, band);
                    const auto quantities = std::span{channel.quantities}.subspan(first, last - first);
                    const auto largest = std::ranges::max(
                        quantities, {}, [](std::int32_t value) -> std::int32_t { return std::abs(value); });
                    const auto magnitude = std::abs(largest);
                    const auto empty = channel.books[index] == detail::aac_zero_book;

                    auto& cost = costs[band];
                    cost.fill(unusable);
                    if (empty) {
                        cost[0] = 0;
                        for (auto book = 1U; book <= detail::aac_escape_book; book++) {
                            const auto tuples = static_cast<std::uint32_t>(quantities.size()) /
                                                detail::aac_codebook_of(book).dimension;
                            cost[book] = (tuples * tables().zero_lengths[book]) + 1;
                        }

                        continue;
                    }

                    auto smallest = 1U;
                    while (smallest < detail::aac_escape_book &&
                           magnitude > detail::aac_codebook_of(smallest).largest) {
                        smallest++;
                    }
                    for (auto book = smallest;
                         book <= std::min<std::uint32_t>(smallest + 3, detail::aac_escape_book); book++) {
                        cost[book] = spectral_bits(quantities, book);
                    }

                    cost[detail::aac_escape_book] = spectral_bits(quantities, detail::aac_escape_book);
                }

                auto totals =
                    std::vector<std::array<std::uint32_t, detail::aac_escape_book + 1>>(window.max_bands);
                auto origins =
                    std::vector<std::array<std::uint8_t, detail::aac_escape_book + 1>>(window.max_bands);
                for (auto band = 0uz; band < window.max_bands; band++) {
                    auto best_before = 0U;
                    auto best_book = std::uint8_t{0};
                    if (band > 0) {
                        best_before = std::ranges::min(totals[band - 1]);
                        best_book = static_cast<std::uint8_t>(
                            std::ranges::find(totals[band - 1], best_before) - totals[band - 1].begin());
                    }
                    for (auto book = 0uz; book <= detail::aac_escape_book; book++) {
                        totals[band][book] = unusable;
                        if (costs[band][book] == unusable) {
                            continue;
                        }

                        const auto started = best_before + header;
                        const auto continued = band == 0 ? unusable : totals[band - 1][book];
                        totals[band][book] = costs[band][book] + std::min(started, continued);
                        origins[band][book] =
                            continued <= started ? static_cast<std::uint8_t>(book) : best_book;
                    }
                }
                if (window.max_bands == 0) {
                    continue;
                }

                auto book = static_cast<std::uint8_t>(std::ranges::min_element(totals.back()) -
                                                      totals.back().begin());
                for (auto band = window.max_bands; band > 0; band--) {
                    channel.books[(group * most_bands) + band - 1] = book;
                    book = origins[band - 1][book];
                }
            }

            auto previous = std::optional<std::int32_t>{};
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    if (channel.books[index] == detail::aac_zero_book) {
                        continue;
                    }

                    const auto [first, last] = band_lines(model, window, group, band);
                    const auto quantities = std::span{channel.quantities}.subspan(first, last - first);
                    if (std::ranges::all_of(quantities,
                                            [](std::int32_t value) -> bool { return value == 0; })) {
                        channel.scales[index] = previous.value_or(-1);
                    }
                    if (channel.scales[index] >= 0) {
                        previous = channel.scales[index];
                    }
                }
            }

            auto first_scale = std::optional<std::int32_t>{};
            for (auto group = 0uz; group < window.groups && !first_scale; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    if (channel.books[index] != detail::aac_zero_book && channel.scales[index] >= 0) {
                        first_scale = channel.scales[index];
                        break;
                    }
                }
            }
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    if (channel.books[index] != detail::aac_zero_book && channel.scales[index] < 0) {
                        channel.scales[index] = first_scale.value_or(detail::aac_scalefactor_offset);
                    }
                }
            }
        }

        static auto write_info(detail::bit_writer& bits, const window_info& window) -> void {
            bits.bits(0, 1);
            bits.bits(static_cast<std::uint32_t>(window.order), 2);
            bits.bits(0, 1);
            if (!window.short_windows()) {
                bits.bits(static_cast<std::uint32_t>(window.max_bands), 6);
                bits.bits(0, 1);
                return;
            }

            bits.bits(static_cast<std::uint32_t>(window.max_bands), 4);
            auto grouping = 0U;
            auto slot = 0uz;
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto member = 0uz; member < window.group_lengths[group]; member++) {
                    if (slot > 0) {
                        grouping = (grouping << 1) | (member > 0 ? 1U : 0U);
                    }

                    slot++;
                }
            }

            bits.bits(grouping, 7);
        }

        static auto write_stream(detail::bit_writer& bits, const band_model& model, const window_info& window,
                                 const coded_channel& channel, bool common) -> void {
            auto first_scale = std::optional<std::int32_t>{};
            for (auto group = 0uz; group < window.groups && !first_scale; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    if (channel.books[index] != detail::aac_zero_book) {
                        first_scale = channel.scales[index];
                        break;
                    }
                }
            }

            const auto global = first_scale.value_or(detail::aac_scalefactor_offset);

            bits.bits(static_cast<std::uint32_t>(global), 8);
            if (!common) {
                write_info(bits, window);
            }

            const auto length_bits = window.short_windows() ? 3U : 5U;
            const auto escape = (1U << length_bits) - 1;
            for (auto group = 0uz; group < window.groups; group++) {
                auto band = 0uz;
                while (band < window.max_bands) {
                    const auto book = channel.books[(group * most_bands) + band];
                    auto end = band;
                    while (end < window.max_bands && channel.books[(group * most_bands) + end] == book) {
                        end++;
                    }

                    bits.bits(book, 4);
                    auto length = static_cast<std::uint32_t>(end - band);
                    while (length >= escape) {
                        bits.bits(escape, length_bits);
                        length -= escape;
                    }

                    bits.bits(length, length_bits);
                    band = end;
                }
            }

            const auto codes = detail::aac_scalefactor_codes();
            auto last = global;
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    if (channel.books[index] == detail::aac_zero_book) {
                        continue;
                    }

                    const auto code = codes[static_cast<std::size_t>(channel.scales[index] - last +
                                                                     detail::aac_difference_offset)];
                    bits.bits(code.bits, code.length);
                    last = channel.scales[index];
                }
            }

            bits.bits(0, 1);
            bits.bits(channel.tns ? 1 : 0, 1);
            if (channel.tns) {
                bits.bits(1, 2);
                bits.bits(1, 1);
                bits.bits(channel.tns->length, 6);
                bits.bits(channel.tns->order, 5);
                bits.bits(0, 1);
                bits.bits(0, 1);
                for (const auto index : std::span{channel.tns->indices}.first(channel.tns->order)) {
                    bits.bits(static_cast<std::uint32_t>(index) & 0xfU, 4);
                }
            }

            bits.bits(0, 1);
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto book = channel.books[(group * most_bands) + band];
                    if (book == detail::aac_zero_book) {
                        continue;
                    }

                    const auto [first, last_line] = band_lines(model, window, group, band);
                    write_spectral(bits, std::span{channel.quantities}.subspan(first, last_line - first),
                                   book);
                }
            }
        }

        auto write_frame(std::vector<std::byte>& into, std::optional<std::size_t> length) -> void {
            into.clear();
            auto bits = detail::bit_writer{into};
            for (const auto& [planned, pair] : std::views::zip(plan.elements, pairs)) {
                const auto& first = coded[planned.inputs[0]];
                bits.bits(static_cast<std::uint32_t>(planned.kind), 3);
                bits.bits(planned.tag, 4);
                if (planned.kind != element::pair) {
                    write_stream(bits, model_for(planned, first.window), first.window, first, false);
                    continue;
                }

                const auto& second = coded[planned.inputs[1]];
                bits.bits(pair.common ? 1 : 0, 1);
                if (pair.common) {
                    const auto& window = first.window;
                    write_info(bits, window);
                    bits.bits(pair.mask, 2);
                    if (pair.mask == 1) {
                        for (auto group = 0uz; group < window.groups; group++) {
                            for (auto band = 0uz; band < window.max_bands; band++) {
                                bits.bits(pair.joints[(group * most_bands) + band], 1);
                            }
                        }
                    }
                }

                write_stream(bits, model_for(planned, first.window), first.window, first, pair.common);
                write_stream(bits, model_for(planned, second.window), second.window, second, pair.common);
            }

            if (length && (8 * *length) > bits.position() + 3) {
                write_fill(bits, (8 * *length) - bits.position() - 3);
            }

            bits.bits(static_cast<std::uint32_t>(element::end), 3);
            bits.align();
        }

        auto code_at(double offset, std::vector<std::byte>& into) -> std::size_t {
            const auto factor = static_cast<float>(std::pow(10.0, offset / 10.0));
            for (auto&& [planned, pair] : std::views::zip(plan.elements, pairs)) {
                const auto inputs = std::span{planned.inputs}.first(planned.kind == element::pair ? 2 : 1);
                for (const auto input : inputs) {
                    auto& channel = coded[input];
                    const auto& model = model_for(planned, channel.window);
                    quantize(model, channel.window, channel, factor);
                    channel.window.max_bands = used_bands(model, channel.window, channel);
                }

                if (pair.common) {
                    auto& left = coded[inputs[0]].window;
                    auto& right = coded[inputs[1]].window;
                    left.max_bands = std::max(left.max_bands, right.max_bands);
                    right.max_bands = left.max_bands;

                    auto all = true;
                    auto any = false;
                    for (auto group = 0uz; group < left.groups; group++) {
                        for (auto band = 0uz; band < left.max_bands; band++) {
                            const auto joint = pair.joints[(group * most_bands) + band] != 0;
                            all = all && joint;
                            any = any || joint;
                        }
                    }

                    pair.mask = 0U;
                    if (any) {
                        pair.mask = all ? 2U : 1U;
                    }
                }
                for (const auto input : inputs) {
                    auto& channel = coded[input];
                    choose_books(model_for(planned, channel.window), channel.window, channel);
                }
            }

            write_frame(into, std::nullopt);
            return into.size() * 8;
        }

        auto balanced(double start) -> std::optional<double> {
            auto known = start;
            auto known_used = static_cast<double>(code_at(known, scratch));
            auto step = known_used >= mean_bits ? balance_step : -balance_step;
            auto tried = known;
            auto tried_used = known_used;
            while ((tried_used >= mean_bits) == (known_used >= mean_bits)) {
                known = tried;
                known_used = tried_used;
                tried = std::clamp(known + step, lowest_offset, highest_offset);
                if (tried == known) {
                    return known_used >= mean_bits ? std::optional{highest_offset} : std::nullopt;
                }

                tried_used = static_cast<double>(code_at(tried, scratch));
                step *= 2.0;
            }

            return known + ((tried - known) * (known_used - mean_bits) / (known_used - tried_used));
        }

        static auto decide(const channel_memory& memory, bool next_attack) -> sequence {
            switch (memory.order) {
            case sequence::long_start:
                return sequence::eight_short;
            case sequence::eight_short:
                return memory.attack || next_attack ? sequence::eight_short : sequence::long_stop;
            default:
                return next_attack ? sequence::long_start : sequence::only_long;
            }
        }

        auto encode(std::span<const float> block, std::vector<std::byte>& into) -> void {
            take(block);

            for (auto&& [planned, pair] : std::views::zip(plan.elements, pairs)) {
                const auto inputs = std::span{planned.inputs}.first(planned.kind == element::pair ? 2 : 1);
                for (const auto input : inputs) {
                    auto& memory = memories[input];
                    auto& channel = coded[input];
                    const auto next_attack = detect_attack(memory);
                    channel.window = window_info{};
                    channel.window.order =
                        planned.kind == element::effects ? sequence::only_long : decide(memory, next_attack);
                    memory.order = channel.window.order;
                    memory.attack = next_attack;
                    transform(memory, channel.window.order, channel);
                }

                pair.common = planned.kind == element::pair &&
                              coded[inputs[0]].window.order == coded[inputs[1]].window.order;
                if (pair.common && coded[inputs[0]].window.short_windows()) {
                    auto energies = std::array<float, most_windows>{};
                    for (auto slot = 0uz; slot < most_windows; slot++) {
                        energies[slot] =
                            coded[inputs[0]].window_energies[slot] + coded[inputs[1]].window_energies[slot];
                    }

                    group_windows(energies, coded[inputs[0]].window);
                    coded[inputs[1]].window = coded[inputs[0]].window;
                } else {
                    for (const auto input : inputs) {
                        if (coded[input].window.short_windows()) {
                            group_windows(coded[input].window_energies, coded[input].window);
                        }
                    }
                }

                for (const auto input : inputs) {
                    auto& channel = coded[input];
                    const auto& model = model_for(planned, channel.window);
                    analyse(memories[input], model, channel.window, channel);
                    order_lines(model, channel.window, channel);
                    channel.tns.reset();
                    if (planned.kind != element::effects && !channel.window.short_windows() &&
                        tns_first + 1 < tns_last) {
                        shape_noise(tns_first, tns_last, model, channel);
                    }
                }
                if (pair.common) {
                    const auto& window = coded[inputs[0]].window;
                    join(model_for(planned, window), window, coded[inputs[0]], coded[inputs[1]], pair.joints);
                }
                for (const auto input : inputs) {
                    auto& channel = coded[input];
                    for (auto line = 0uz; line < frame_length; line++) {
                        channel.roots[line] = std::sqrt(std::abs(channel.values[line]));
                        channel.magnitudes[line] = channel.roots[line] * std::sqrt(channel.roots[line]);
                    }
                }
            }

            const auto capacity = channel_buffer * static_cast<double>(memories.size());
            const auto available = reservoir + mean_bits;
            const auto most = static_cast<std::size_t>(std::min(available, capacity)) / 8 * 8;
            const auto least = available - reservoir_limit;
            if (const auto found = balanced(level.value_or(0.0)); found) {
                level = level ? *level + (level_smoothing * (*found - *level)) : *found;
            }

            const auto error = reservoir_limit > 0.0 ? (reservoir / reservoir_limit) - steady_fullness : 0.0;
            const auto offset = std::clamp(level.value_or(lowest_offset) - (offset_swing * error),
                                           lowest_offset, highest_offset);
            auto used = code_at(offset, into);
            if (used > most) {
                auto low = offset;
                auto high = highest_offset;
                if (code_at(high, scratch) > most) {
                    high = std::numeric_limits<double>::infinity();
                }
                for (auto step = 0; step < search_steps && std::isfinite(high); step++) {
                    const auto middle = (low + high) / 2.0;
                    if (code_at(middle, scratch) > most) {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }

                used = code_at(high, into);
            } else if (static_cast<double>(used) < least && offset > lowest_offset) {
                auto low = lowest_offset;
                auto high = offset;
                auto low_used = code_at(low, scratch);
                for (auto step = 0; step < search_steps && static_cast<double>(low_used) >= least; step++) {
                    const auto middle = (low + high) / 2.0;
                    if (const auto middle_used = code_at(middle, scratch);
                        static_cast<double>(middle_used) >= least) {
                        low = middle;
                        low_used = middle_used;
                    } else {
                        high = middle;
                    }
                }

                used = code_at(low_used <= most ? low : high, into);
            }
            if (static_cast<double>(used) < least) {
                const auto length = std::min(static_cast<std::size_t>(std::ceil(least / 8.0)), most / 8);
                write_frame(into, length);
                used = into.size() * 8;
            }

            reservoir = available - static_cast<double>(used);
        }
    };

    aac::encoder::encoder(std::unique_ptr<encoder::state> state) noexcept : m_state(std::move(state)) {}
    aac::encoder::encoder(encoder&& other) noexcept = default;
    auto aac::encoder::operator=(encoder&& other) noexcept -> encoder& = default;
    aac::encoder::~encoder() = default;

    auto aac::encoder::make(const media::sound_info& info, const aac& settings)
        -> std::expected<encoder, rei::error> {
        if (std::ranges::find(detail::aac_rates, info.rate) == detail::aac_rates.end()) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("AAC has no sample rate of {} Hz", info.rate),
            });
        }

        auto plan = plan_of(info.channels);
        if (!plan) {
            return std::unexpected(plan.error());
        }

        const auto channels = info.channels.count;
        const auto bitrate = settings.bitrate.value_or(channels * std::min(64'000U, info.rate * 3 / 2));
        const auto least = ((channels * info.rate) + 15) / 16;
        const auto most = 6 * info.rate * channels;
        if (bitrate < least || bitrate > most) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "an AAC bitrate for {} channels at {} Hz lies between {} and {} bits per second, not {}",
                    channels, info.rate, least, most, bitrate),
            });
        }

        const auto rate_index = static_cast<std::uint32_t>(detail::aac_rate_index(info.rate));
        const auto bands = detail::aac_bands_of(info.rate, frame_length);
        const auto cutoff = cutoff_of(static_cast<double>(bitrate) / channels, info.rate);
        auto made = std::make_unique<encoder::state>(encoder::state{
            .stream = {},
            .plan = *std::move(plan),
            .long_model = model_of(bands.long_offsets, frame_length, info.rate, cutoff),
            .short_model = model_of(bands.short_offsets, short_length, info.rate, cutoff),
            .effects_model = model_of(bands.long_offsets, frame_length, info.rate, effects_cutoff),
            .memories = std::vector<channel_memory>(channels),
            .coded = std::vector<coded_channel>(channels),
            .pairs = {},
            .scratch = {},
            .tns_first = 0,
            .tns_last = 0,
            .mean_bits = static_cast<double>(bitrate) * frame_length / info.rate,
        });

        auto& state = *made;
        const auto line_width = static_cast<double>(info.rate) / (2.0 * frame_length);
        state.tns_last = std::min<std::size_t>(bands.tns_long, state.long_model.coded);
        while (state.tns_first < state.tns_last &&
               static_cast<double>(bands.long_offsets[state.tns_first]) * line_width < tns_from) {
            state.tns_first++;
        }

        const auto elements = state.plan.elements.size();
        state.pairs.resize(elements);
        state.reservoir_limit = (channel_buffer * channels) - state.mean_bits;
        state.reservoir = steady_fullness * state.reservoir_limit;
        for (auto i = 0uz; i < state.hann.size(); i++) {
            state.hann[i] = static_cast<float>(
                0.5 - (0.5 * std::cos(2.0 * std::numbers::pi * (static_cast<double>(i) + 0.5) /
                                      static_cast<double>(state.hann.size()))));
        }

        state.stream = media::audio_stream{
            .codec = "aac",
            .config = config_of(state.plan, rate_index),
            .sound = info,
            .time_base = {.numerator = 1, .denominator = info.rate},
            .priming = encoder_priming,
        };
        state.stream.preroll = detail::preroll_of(state.stream);
        return encoder{std::move(made)};
    }

    auto aac::encoder::stream() const noexcept -> const media::audio_stream& {
        return m_state->stream;
    }

    auto aac::encoder::block() noexcept -> media::ticks {
        return frame_length;
    }

    auto aac::encoder::encode(std::span<const float> block, std::vector<std::byte>& into)
        -> std::expected<void, rei::error> {
        const auto expected = frame_length * m_state->memories.size();
        if (block.size() != expected) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the AAC encoder takes blocks of {} samples, not {}", expected, block.size()),
            });
        }

        m_state->encode(block, into);
        return {};
    }
} // namespace rei::media
