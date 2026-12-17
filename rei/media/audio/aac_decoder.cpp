#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <numbers>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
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

        constexpr auto most_windows = 8uz;
        constexpr auto most_bands = 64uz;
        constexpr auto longest_frame = 1'024uz;
        constexpr auto most_elements = 256uz;
        constexpr auto most_pulses = 4uz;
        constexpr auto largest_pulse = 15uz;
        constexpr auto most_filters = 3uz;
        constexpr auto longest_order = 12uz;
        constexpr auto shortest_order = 7uz;
        constexpr auto largest_position = 255;
        constexpr auto output_scale = 32'768.0;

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

        struct huffman_entry {
            std::int16_t symbol;
            std::uint8_t length;
            std::uint8_t extra;
        };

        class huffman_table {
          private:
            static constexpr auto primary = 10U;

            std::vector<huffman_entry> m_entries;

          public:
            explicit huffman_table(std::span<const detail::aac_code> codes) : m_entries(1U << primary) {
                auto longest = std::array<std::uint8_t, 1U << primary>{};
                for (const auto& code : codes) {
                    if (code.length > primary) {
                        const auto prefix = code.bits >> (code.length - primary);
                        longest[prefix] =
                            std::max(longest[prefix], static_cast<std::uint8_t>(code.length - primary));
                    }
                }
                for (auto prefix = 0uz; prefix < longest.size(); prefix++) {
                    if (longest[prefix] > 0) {
                        m_entries[prefix] = {
                            .symbol = static_cast<std::int16_t>(m_entries.size()),
                            .length = 0,
                            .extra = longest[prefix],
                        };
                        m_entries.resize(m_entries.size() + (1uz << longest[prefix]));
                    }
                }

                for (auto symbol = 0uz; symbol < codes.size(); symbol++) {
                    const auto& code = codes[symbol];
                    const auto leaf = huffman_entry{
                        .symbol = static_cast<std::int16_t>(symbol),
                        .length = code.length,
                        .extra = 0,
                    };
                    if (code.length <= primary) {
                        const auto first = code.bits << (primary - code.length);
                        std::fill_n(m_entries.begin() + first, 1uz << (primary - code.length), leaf);
                        continue;
                    }

                    const auto rest_length = code.length - primary;
                    const auto& pointer = m_entries[code.bits >> rest_length];
                    const auto rest = code.bits & ((1U << rest_length) - 1);
                    const auto first =
                        static_cast<std::size_t>(pointer.symbol) + (rest << (pointer.extra - rest_length));
                    std::fill_n(m_entries.begin() + static_cast<std::ptrdiff_t>(first),
                                1uz << (pointer.extra - rest_length), leaf);
                }
            }

            auto read(detail::fast_bit_reader& bits) const noexcept -> std::int32_t {
                const auto& first = m_entries[bits.peek(primary)];
                if (first.extra == 0) {
                    bits.skip(first.length);
                    return first.symbol;
                }

                bits.skip(primary);
                const auto& second =
                    m_entries[static_cast<std::size_t>(first.symbol) + bits.peek(first.extra)];
                bits.skip(second.length - primary);
                return second.symbol;
            }
        };

        using quantity_tuple = std::array<std::int8_t, 4>;

        struct decoding_tables {
            huffman_table scalefactors;
            std::vector<huffman_table> books;
            std::vector<std::vector<quantity_tuple>> tuples;
            std::vector<float> powers;
            std::array<float, 256> gains;
        };

        auto tables() -> const decoding_tables& {
            static const auto made = [] -> decoding_tables {
                auto built = decoding_tables{
                    .scalefactors = huffman_table{detail::aac_scalefactor_codes()},
                    .books = {},
                    .tuples = {},
                    .powers =
                        std::vector<float>(detail::aac_largest_quantity + (most_pulses * largest_pulse) + 1),
                    .gains = {},
                };
                for (auto book = 1U; book <= detail::aac_escape_book; book++) {
                    const auto& codebook = detail::aac_codebook_of(book);
                    built.books.emplace_back(codebook.codes);

                    const auto base = codebook.sign ? (2 * codebook.largest) + 1 : codebook.largest + 1;
                    const auto offset = codebook.sign ? codebook.largest : 0;
                    auto tuples = std::vector<quantity_tuple>(codebook.codes.size());
                    for (auto index = 0uz; index < tuples.size(); index++) {
                        auto rest = static_cast<std::int32_t>(index);
                        for (auto i = codebook.dimension; i > 0; i--) {
                            tuples[index][i - 1] = static_cast<std::int8_t>((rest % base) - offset);
                            rest /= base;
                        }
                    }

                    built.tuples.push_back(std::move(tuples));
                }
                for (auto i = 0uz; i < built.powers.size(); i++) {
                    built.powers[i] = static_cast<float>(std::pow(static_cast<double>(i), 4.0 / 3.0));
                }
                for (auto i = 0uz; i < built.gains.size(); i++) {
                    built.gains[i] = static_cast<float>(
                        std::exp2(0.25 * (static_cast<double>(i) - detail::aac_scalefactor_offset)));
                }

                return built;
            }();

            return made;
        }

        auto truncated() -> std::unexpected<rei::error> {
            return std::unexpected(
                rei::error{media::error_code::truncated, "the AAC packet ends inside its data"});
        }

        struct frame_shape {
            std::uint32_t length;
            std::uint32_t short_length;
            detail::aac_bands bands;

            [[nodiscard]] auto long_bands() const noexcept -> std::uint32_t {
                return static_cast<std::uint32_t>(bands.long_offsets.size() - 1);
            }
            [[nodiscard]] auto short_bands() const noexcept -> std::uint32_t {
                return static_cast<std::uint32_t>(bands.short_offsets.size() - 1);
            }
        };

        struct window_info {
            sequence order{sequence::only_long};
            std::uint8_t shape{};
            std::uint32_t max_bands{};
            std::uint32_t groups{1};
            std::array<std::uint8_t, most_windows> group_lengths{1};

            [[nodiscard]] auto short_windows() const noexcept -> bool {
                return order == sequence::eight_short;
            }
        };

        struct tns_filter {
            std::uint32_t length{};
            std::uint32_t order{};
            bool downward{};
            std::array<float, longest_order> coefficients{};
        };

        struct tns_window {
            std::uint32_t count{};
            std::array<tns_filter, most_filters> filters{};
        };

        struct channel_stream {
            window_info window;
            std::array<std::uint8_t, most_windows * most_bands> books{};
            std::array<std::int32_t, most_windows * most_bands> scales{};
            std::array<std::int32_t, longest_frame> quantities{};
            std::array<float, longest_frame> spectrum{};
            std::array<tns_window, most_windows> tns{};
            bool tns_present{};
        };

        struct channel_state {
            std::array<float, longest_frame> overlap{};
            std::uint8_t shape{};
        };

        struct placement {
            element kind;
            std::uint8_t tag;
            std::array<std::size_t, 2> outputs;
        };

        struct program {
            std::vector<placement> places;
            media::channel_layout layout;
            bool tagged;
        };

        auto program_of(std::span<const detail::aac_channel_element> elements, bool tagged) -> program {
            auto mask = 0U;
            auto named = true;
            auto count = 0uz;
            for (const auto& placed : elements) {
                const auto width = placed.kind == element::pair ? 2uz : 1uz;
                for (auto i = 0uz; i < width; i++) {
                    const auto speaker = placed.speakers[i];
                    named = named && speaker != 0 && (mask & speaker) == 0;
                    mask |= speaker;
                }

                count += width;
            }

            auto made = program{
                .places = {},
                .layout = {.count = static_cast<std::uint32_t>(count), .speakers = named ? mask : 0},
                .tagged = tagged,
            };
            auto next = 0uz;
            for (const auto& placed : elements) {
                auto outputs = std::array<std::size_t, 2>{};
                const auto width = placed.kind == element::pair ? 2uz : 1uz;
                for (auto i = 0uz; i < width; i++) {
                    outputs[i] =
                        named ? static_cast<std::size_t>(std::popcount(mask & (placed.speakers[i] - 1)))
                              : next;
                    next++;
                }

                made.places.push_back({.kind = placed.kind, .tag = placed.tag, .outputs = outputs});
            }

            return made;
        }

        auto configured_program(std::uint32_t configuration) -> std::optional<program> {
            constexpr auto center =
                detail::aac_channel_element{.kind = element::single, .tag = 0, .speakers = {front_center, 0}};
            constexpr auto front = detail::aac_channel_element{
                .kind = element::pair,
                .tag = 0,
                .speakers = {front_left, front_right},
            };
            constexpr auto inner = detail::aac_channel_element{
                .kind = element::pair,
                .tag = 0,
                .speakers = {front_left_center, front_right_center},
            };
            constexpr auto back = detail::aac_channel_element{
                .kind = element::pair,
                .tag = 0,
                .speakers = {back_left, back_right},
            };
            constexpr auto side = detail::aac_channel_element{
                .kind = element::pair,
                .tag = 0,
                .speakers = {side_left, side_right},
            };
            constexpr auto rear =
                detail::aac_channel_element{.kind = element::single, .tag = 0, .speakers = {back_center, 0}};
            constexpr auto effects = detail::aac_channel_element{
                .kind = element::effects,
                .tag = 0,
                .speakers = {low_frequency, 0},
            };

            auto elements = std::vector<detail::aac_channel_element>{};
            switch (configuration) {
            case 1:
                elements = {center};
                break;
            case 2:
                elements = {front};
                break;
            case 3:
                elements = {center, front};
                break;
            case 4:
                elements = {center, front, rear};
                break;
            case 5:
                elements = {center, front, back};
                break;
            case 6:
                elements = {center, front, back, effects};
                break;
            case 7:
                elements = {center, inner, front, back, effects};
                break;
            case 11:
                elements = {center, front, back, rear, effects};
                break;
            case 12:
                elements = {center, front, side, back, effects};
                break;
            default:
                return std::nullopt;
            }

            return program_of(elements, false);
        }

        auto read_program(detail::fast_bit_reader& bits) -> std::expected<program, rei::error> {
            return detail::read_aac_program(bits).transform(
                [](const std::vector<detail::aac_channel_element>& elements) -> program {
                    return program_of(elements, true);
                });
        }

        auto read_window_info(detail::fast_bit_reader& bits, const frame_shape& frame, window_info& info)
            -> std::expected<void, rei::error> {
            bits.skip(1);
            info.order = static_cast<sequence>(bits.bits(2));
            info.shape = static_cast<std::uint8_t>(bits.bits(1));
            if (info.short_windows()) {
                info.max_bands = bits.bits(4);
                const auto grouping = bits.bits(7);
                info.groups = 1;
                info.group_lengths = {1};
                for (auto i = 0U; i < 7; i++) {
                    if ((grouping & (1U << (6 - i))) != 0) {
                        info.group_lengths[info.groups - 1]++;
                    } else {
                        info.group_lengths[info.groups] = 1;
                        info.groups++;
                    }
                }
                if (info.max_bands > frame.short_bands()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the AAC packet codes {} of {} short window bands", info.max_bands,
                                    frame.short_bands()),
                    });
                }

                return {};
            }

            info.max_bands = bits.bits(6);
            info.groups = 1;
            info.group_lengths = {1};
            if (bits.flag()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    "the AAC packet uses prediction, which AAC-LC doesn't have",
                });
            }
            if (info.max_bands > frame.long_bands()) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the AAC packet codes {} of {} bands", info.max_bands, frame.long_bands()),
                });
            }

            return {};
        }

        auto read_sections(detail::fast_bit_reader& bits, channel_stream& stream)
            -> std::expected<void, rei::error> {
            const auto& window = stream.window;
            const auto width = window.short_windows() ? 3U : 5U;
            const auto escape = (1U << width) - 1;
            std::ranges::fill(stream.books, detail::aac_zero_book);
            for (auto group = 0uz; group < window.groups; group++) {
                auto band = 0U;
                while (band < window.max_bands) {
                    if (bits.overran()) {
                        return truncated();
                    }

                    const auto book = static_cast<std::uint8_t>(bits.bits(4));
                    if (book == detail::aac_reserved_book) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            "the AAC packet uses the reserved codebook 12",
                        });
                    }

                    auto length = 0U;
                    auto step = escape;
                    while (step == escape && !bits.overran()) {
                        step = bits.bits(width);
                        length += step;
                    }
                    if (band + length > window.max_bands) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            "an AAC section runs past the last coded band",
                        });
                    }

                    std::fill_n(stream.books.begin() +
                                    static_cast<std::ptrdiff_t>((group * most_bands) + band),
                                length, book);
                    band += length;
                }
            }

            return {};
        }

        auto read_scales(detail::fast_bit_reader& bits, std::uint32_t global_gain, channel_stream& stream)
            -> std::expected<void, rei::error> {
            const auto& codes = tables().scalefactors;
            auto scale = static_cast<std::int32_t>(global_gain);
            auto position = 0;
            auto noise = static_cast<std::int32_t>(global_gain) - detail::aac_noise_offset;
            auto first_noise = true;
            for (auto group = 0uz; group < stream.window.groups; group++) {
                for (auto band = 0uz; band < stream.window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    const auto book = stream.books[index];
                    if (book == detail::aac_zero_book) {
                        stream.scales[index] = 0;
                    } else if (book == detail::aac_intensity_book ||
                               book == detail::aac_opposed_intensity_book) {
                        position += codes.read(bits) - detail::aac_difference_offset;
                        if (std::abs(position) > largest_position) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                "an AAC intensity position leaves its range",
                            });
                        }

                        stream.scales[index] = position;
                    } else if (book == detail::aac_noise_book) {
                        noise += first_noise ? static_cast<std::int32_t>(bits.bits(9)) - 256
                                             : codes.read(bits) - detail::aac_difference_offset;
                        first_noise = false;
                        if (std::abs(noise) > largest_position) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                "an AAC noise energy leaves its range",
                            });
                        }

                        stream.scales[index] = noise;
                    } else {
                        scale += codes.read(bits) - detail::aac_difference_offset;
                        if (scale < 0 || scale > 255) {
                            return std::unexpected(rei::error{
                                media::error_code::invalid_data,
                                std::format("an AAC scalefactor of {} leaves the range 0 to 255", scale),
                            });
                        }

                        stream.scales[index] = scale;
                    }
                }
            }

            return {};
        }

        auto read_tns(detail::fast_bit_reader& bits, channel_stream& stream)
            -> std::expected<void, rei::error> {
            const auto short_windows = stream.window.short_windows();
            const auto windows = short_windows ? most_windows : 1uz;
            const auto largest = short_windows ? shortest_order : longest_order;
            for (auto& window : stream.tns | std::views::take(windows)) {
                window.count = bits.bits(short_windows ? 1 : 2);
                if (window.count == 0) {
                    continue;
                }

                const auto resolution = bits.bits(1) + 3;
                for (auto& filter : window.filters | std::views::take(window.count)) {
                    filter.length = bits.bits(short_windows ? 4 : 6);
                    filter.order = bits.bits(short_windows ? 3 : 5);
                    if (filter.order > largest) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            std::format("an AAC TNS filter has order {}, more than {}", filter.order,
                                        largest),
                        });
                    }
                    if (filter.order == 0) {
                        continue;
                    }

                    filter.downward = bits.flag();
                    const auto width = resolution - bits.bits(1);
                    const auto half = static_cast<double>(1U << (resolution - 1));
                    auto reflections = std::array<double, longest_order>{};
                    for (auto i = 0uz; i < filter.order; i++) {
                        const auto value = static_cast<double>(bits.signed_bits(width));
                        const auto step = value >= 0 ? (half - 0.5) : (half + 0.5);
                        reflections[i] = std::sin(value / (step / (std::numbers::pi / 2.0)));
                    }

                    auto lpc = std::array<double, longest_order + 1>{1.0};
                    for (auto degree = 1uz; degree <= filter.order; degree++) {
                        auto next = lpc;
                        for (auto i = 1uz; i < degree; i++) {
                            next[i] = lpc[i] + (reflections[degree - 1] * lpc[degree - i]);
                        }

                        next[degree] = reflections[degree - 1];
                        lpc = next;
                    }
                    for (auto i = 0uz; i < filter.order; i++) {
                        filter.coefficients[i] = static_cast<float>(lpc[i + 1]);
                    }
                }
            }

            return {};
        }

        auto read_spectrum(detail::fast_bit_reader& bits, const frame_shape& frame, channel_stream& stream)
            -> std::expected<void, rei::error> {
            const auto& all = tables();
            const auto& window = stream.window;
            const auto short_windows = window.short_windows();
            const auto& offsets = short_windows ? frame.bands.short_offsets : frame.bands.long_offsets;
            const auto stride = short_windows ? frame.short_length : frame.length;
            std::ranges::fill(stream.quantities, 0);

            auto first_window = 0uz;
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto book = stream.books[(group * most_bands) + band];
                    if (book == detail::aac_zero_book || book > detail::aac_escape_book) {
                        continue;
                    }

                    const auto& codebook = detail::aac_codebook_of(book);
                    const auto& codes = all.books[book - 1];
                    const auto& tuples = all.tuples[book - 1];
                    const auto dimension = codebook.dimension;
                    for (auto member = 0uz; member < window.group_lengths[group]; member++) {
                        const auto base = ((first_window + member) * stride);
                        for (auto k = offsets[band]; k < offsets[band + 1]; k += dimension) {
                            const auto tuple = tuples[static_cast<std::size_t>(codes.read(bits))];
                            for (auto i = 0uz; i < dimension; i++) {
                                auto value = static_cast<std::int32_t>(tuple[i]);
                                if (!codebook.sign && value != 0 && bits.flag()) {
                                    value = -value;
                                }

                                stream.quantities[base + k + i] = value;
                            }
                            if (book != detail::aac_escape_book) {
                                continue;
                            }

                            for (auto i = 0uz; i < dimension; i++) {
                                auto& value = stream.quantities[base + k + i];
                                if (std::abs(value) != 16) {
                                    continue;
                                }

                                auto ones = 0U;
                                while (bits.flag()) {
                                    ones++;
                                    if (ones > 8) {
                                        return std::unexpected(rei::error{
                                            media::error_code::invalid_data,
                                            "an AAC escape sequence is longer than 8191 allows",
                                        });
                                    }
                                }

                                const auto magnitude =
                                    static_cast<std::int32_t>((1U << (ones + 4)) + bits.bits(ones + 4));
                                value = value < 0 ? -magnitude : magnitude;
                            }
                        }
                    }
                }

                first_window += window.group_lengths[group];
                if (bits.overran()) {
                    return truncated();
                }
            }

            return {};
        }

        auto dequantize(const frame_shape& frame, channel_stream& stream) -> void {
            const auto& all = tables();
            const auto& window = stream.window;
            const auto short_windows = window.short_windows();
            const auto& offsets = short_windows ? frame.bands.short_offsets : frame.bands.long_offsets;
            const auto stride = short_windows ? frame.short_length : frame.length;
            std::ranges::fill(stream.spectrum, 0.0f);

            auto first_window = 0uz;
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    const auto book = stream.books[index];
                    if (book == detail::aac_zero_book || book > detail::aac_escape_book) {
                        continue;
                    }

                    const auto gain = all.gains[static_cast<std::size_t>(stream.scales[index])];
                    for (auto member = 0uz; member < window.group_lengths[group]; member++) {
                        const auto base = ((first_window + member) * stride);
                        for (auto k = base + offsets[band]; k < base + offsets[band + 1]; k++) {
                            const auto value = stream.quantities[k];
                            const auto magnitude =
                                all.powers[static_cast<std::size_t>(std::abs(value))] * gain;
                            stream.spectrum[k] = value < 0 ? -magnitude : magnitude;
                        }
                    }
                }

                first_window += window.group_lengths[group];
            }
        }

        auto read_stream(detail::fast_bit_reader& bits, const frame_shape& frame, bool common,
                         channel_stream& stream) -> std::expected<void, rei::error> {
            const auto global_gain = bits.bits(8);
            if (!common) {
                if (auto read = read_window_info(bits, frame, stream.window); !read) {
                    return read;
                }
            }
            if (auto read = read_sections(bits, stream); !read) {
                return read;
            }
            if (auto read = read_scales(bits, global_gain, stream); !read) {
                return read;
            }

            auto pulses = std::array<std::pair<std::size_t, std::int32_t>, most_pulses>{};
            auto pulse_count = 0uz;
            if (bits.flag()) {
                if (stream.window.short_windows()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "an AAC packet has pulse data in short windows",
                    });
                }

                pulse_count = bits.bits(2) + 1uz;
                const auto start = bits.bits(6);
                if (start >= frame.long_bands()) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "AAC pulse data starts past the last band",
                    });
                }

                auto position = static_cast<std::size_t>(frame.bands.long_offsets[start]);
                for (auto i = 0uz; i < pulse_count; i++) {
                    position += bits.bits(5);
                    pulses[i] = {position, static_cast<std::int32_t>(bits.bits(4))};
                    if (position >= frame.length) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            "an AAC pulse lies past the end of the spectrum",
                        });
                    }
                }
            }

            stream.tns_present = bits.flag();
            if (stream.tns_present) {
                if (auto read = read_tns(bits, stream); !read) {
                    return read;
                }
            }
            if (bits.flag()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    "the AAC packet has gain control data, which only AAC SSR has",
                });
            }
            if (auto read = read_spectrum(bits, frame, stream); !read) {
                return read;
            }

            for (auto i = 0uz; i < pulse_count; i++) {
                auto& value = stream.quantities[pulses[i].first];
                value += value > 0 ? pulses[i].second : -pulses[i].second;
            }

            dequantize(frame, stream);
            return {};
        }

        auto element_name(element kind) -> std::string_view {
            switch (kind) {
            case element::single:
                return "single channel element";
            case element::pair:
                return "channel pair element";
            case element::effects:
                return "LFE element";
            default:
                return "element";
            }
        }

        auto skip_data(detail::fast_bit_reader& bits) -> void {
            bits.skip(4);
            const auto aligned = bits.flag();
            auto count = bits.bits(8);
            if (count == 255) {
                count += bits.bits(8);
            }
            if (aligned) {
                bits.align();
            }

            bits.skip_far(8uz * count);
        }

        auto skip_fill(detail::fast_bit_reader& bits) -> void {
            auto count = bits.bits(4);
            if (count == 15) {
                count += bits.bits(8) - 1;
            }

            bits.skip_far(8uz * count);
        }
    } // namespace

    struct aac::decoder::state {
        frame_shape frame;
        std::optional<program> layout;
        std::uint32_t expected_channels;
        std::vector<channel_state> channels;
        std::vector<channel_stream> streams;
        std::vector<bool> filled;
        detail::aac_mdct long_transform;
        detail::aac_mdct short_transform;
        std::array<float, 2 * longest_frame> buffer{};
        std::array<float, longest_frame / 4> piece{};
        std::array<std::int32_t, most_windows * most_bands> joint{};
        std::uint32_t seed{0x9e3779b9};

        auto random() noexcept -> float {
            seed = (seed * 1'664'525U) + 1'013'904'223U;
            return static_cast<float>(static_cast<std::int32_t>(seed));
        }

        auto fill_noise(channel_stream& stream, const channel_stream& partner, bool paired) -> void {
            const auto& window = stream.window;
            const auto short_windows = window.short_windows();
            const auto& offsets = short_windows ? frame.bands.short_offsets : frame.bands.long_offsets;
            const auto stride = short_windows ? frame.short_length : frame.length;
            auto first_window = 0uz;
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    if (stream.books[index] != detail::aac_noise_book) {
                        continue;
                    }

                    const auto same =
                        paired && joint[index] != 0 && partner.books[index] == detail::aac_noise_book;
                    const auto gain =
                        static_cast<float>(std::exp2(0.25 * static_cast<double>(stream.scales[index])));
                    for (auto member = 0uz; member < window.group_lengths[group]; member++) {
                        const auto first = ((first_window + member) * stride) + offsets[band];
                        const auto last = ((first_window + member) * stride) + offsets[band + 1];
                        auto energy = 0.0;
                        for (auto k = first; k < last; k++) {
                            stream.spectrum[k] = same ? partner.spectrum[k] : random();
                            energy += static_cast<double>(stream.spectrum[k]) * stream.spectrum[k];
                        }

                        const auto scale = energy > 0.0 ? gain / static_cast<float>(std::sqrt(energy)) : 0.0f;
                        for (auto k = first; k < last; k++) {
                            stream.spectrum[k] *= scale;
                        }
                    }
                }

                first_window += window.group_lengths[group];
            }
        }

        auto join(channel_stream& left, channel_stream& right, std::uint32_t mask) -> void {
            const auto& window = right.window;
            const auto short_windows = window.short_windows();
            const auto& offsets = short_windows ? frame.bands.short_offsets : frame.bands.long_offsets;
            const auto stride = short_windows ? frame.short_length : frame.length;
            auto first_window = 0uz;
            for (auto group = 0uz; group < window.groups; group++) {
                for (auto band = 0uz; band < window.max_bands; band++) {
                    const auto index = (group * most_bands) + band;
                    const auto left_book = left.books[index];
                    const auto right_book = right.books[index];
                    const auto intensity = right_book == detail::aac_intensity_book ||
                                           right_book == detail::aac_opposed_intensity_book;
                    const auto middle_side = joint[index] != 0 && left_book < detail::aac_noise_book &&
                                             right_book < detail::aac_noise_book;
                    if (!intensity && !middle_side) {
                        continue;
                    }

                    auto factor = 0.0f;
                    if (intensity) {
                        const auto sign = (right_book == detail::aac_intensity_book ? 1.0f : -1.0f) *
                                          (mask == 1 && joint[index] != 0 ? -1.0f : 1.0f);
                        factor = sign * static_cast<float>(
                                            std::exp2(-0.25 * static_cast<double>(right.scales[index])));
                    }
                    for (auto member = 0uz; member < window.group_lengths[group]; member++) {
                        const auto first = ((first_window + member) * stride) + offsets[band];
                        const auto last = ((first_window + member) * stride) + offsets[band + 1];
                        for (auto k = first; k < last; k++) {
                            if (intensity) {
                                right.spectrum[k] = left.spectrum[k] * factor;
                            } else {
                                const auto middle = left.spectrum[k];
                                const auto side = right.spectrum[k];
                                left.spectrum[k] = middle + side;
                                right.spectrum[k] = middle - side;
                            }
                        }
                    }
                }

                first_window += window.group_lengths[group];
            }
        }

        auto apply_tns(channel_stream& stream) -> void {
            const auto& window = stream.window;
            const auto short_windows = window.short_windows();
            const auto& offsets = short_windows ? frame.bands.short_offsets : frame.bands.long_offsets;
            const auto stride = short_windows ? frame.short_length : frame.length;
            const auto bands = static_cast<std::uint32_t>(offsets.size() - 1);
            const auto limit = std::min(
                {short_windows ? frame.bands.tns_short : frame.bands.tns_long, window.max_bands, bands});
            const auto windows = short_windows ? most_windows : 1uz;
            for (auto slot = 0uz; slot < windows; slot++) {
                auto top = bands;
                for (const auto& filter :
                     stream.tns[slot].filters | std::views::take(stream.tns[slot].count)) {
                    const auto bottom = top > filter.length ? top - filter.length : 0U;
                    const auto start = (slot * stride) + offsets[std::min(bottom, limit)];
                    const auto end = (slot * stride) + offsets[std::min(top, limit)];
                    top = bottom;
                    if (filter.order == 0 || end <= start) {
                        continue;
                    }

                    auto history = std::array<float, longest_order>{};
                    const auto size = end - start;
                    for (auto i = 0uz; i < size; i++) {
                        const auto where = filter.downward ? end - 1 - i : start + i;
                        auto value = stream.spectrum[where];
                        for (auto j = 0uz; j < filter.order; j++) {
                            value -= filter.coefficients[j] * history[j];
                        }
                        for (auto j = filter.order - 1; j > 0; j--) {
                            history[j] = history[j - 1];
                        }

                        history[0] = value;
                        stream.spectrum[where] = value;
                    }
                }
            }
        }

        auto synthesize(channel_stream& stream, channel_state& channel, std::span<float> output) -> void {
            if (stream.tns_present) {
                apply_tns(stream);
            }

            const auto length = frame.length;
            const auto short_length = frame.short_length;
            const auto margin = (length - short_length) / 2;
            const auto& window = stream.window;
            const auto long_rise = detail::aac_window(length, channel.shape);
            const auto long_fall = detail::aac_window(length, window.shape);
            const auto short_rise = detail::aac_window(short_length, channel.shape);
            const auto short_fall = detail::aac_window(short_length, window.shape);
            const auto samples = std::span{buffer}.first(2uz * length);
            if (window.short_windows()) {
                const auto current = detail::aac_window(short_length, window.shape);
                std::ranges::fill(samples, 0.0f);
                for (auto slot = 0uz; slot < most_windows; slot++) {
                    const auto piece_samples = std::span{piece}.first(2uz * short_length);
                    short_transform.inverse(
                        std::span{stream.spectrum}.subspan(slot * short_length, short_length), piece_samples);
                    const auto rise = slot == 0 ? short_rise : current;
                    const auto start = margin + (slot * short_length);
                    for (auto index = 0uz; index < short_length; index++) {
                        samples[start + index] += piece_samples[index] * rise[index];
                        samples[start + short_length + index] +=
                            piece_samples[short_length + index] * short_fall[short_length - 1 - index];
                    }
                }
            } else {
                long_transform.inverse(std::span{stream.spectrum}.first(length), samples);
                if (window.order == sequence::long_stop) {
                    for (auto index = 0uz; index < margin; index++) {
                        samples[index] = 0.0f;
                    }
                    for (auto index = 0uz; index < short_length; index++) {
                        samples[margin + index] *= short_rise[index];
                    }
                } else {
                    for (auto index = 0uz; index < length; index++) {
                        samples[index] *= long_rise[index];
                    }
                }
                if (window.order == sequence::long_start) {
                    for (auto index = 0uz; index < short_length; index++) {
                        samples[length + margin + index] *= short_fall[short_length - 1 - index];
                    }
                    for (auto index = length + margin + short_length; index < 2uz * length; index++) {
                        samples[index] = 0.0f;
                    }
                } else {
                    for (auto index = 0uz; index < length; index++) {
                        samples[length + index] *= long_fall[length - 1 - index];
                    }
                }
            }

            for (auto index = 0uz; index < length; index++) {
                output[index] = samples[index] + channel.overlap[index];
                channel.overlap[index] = samples[length + index];
            }

            channel.shape = window.shape;
        }

        auto place_of(element kind, std::uint8_t tag, std::array<std::size_t, 4>& seen) const
            -> std::optional<placement> {
            const auto& places = layout->places;
            if (layout->tagged) {
                const auto found = std::ranges::find_if(places, [&](const placement& place) -> bool {
                    return place.kind == kind && place.tag == tag;
                });
                return found != places.end() ? std::optional{*found} : std::nullopt;
            }

            auto skipped = seen[static_cast<std::size_t>(kind)]++;
            for (const auto& place : places) {
                if (place.kind == kind && skipped-- == 0) {
                    return place;
                }
            }

            return std::nullopt;
        }

        auto adopt(program read) -> std::expected<void, rei::error> {
            if (layout) {
                return {};
            }
            if (read.layout.count != expected_channels) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the AAC program config element places {} channels, the stream has {}",
                                read.layout.count, expected_channels),
                });
            }

            layout = std::move(read);
            return {};
        }
    };

    aac::decoder::decoder(std::unique_ptr<decoder::state> state) noexcept : m_state(std::move(state)) {}
    aac::decoder::decoder(decoder&& other) noexcept = default;
    auto aac::decoder::operator=(decoder&& other) noexcept -> decoder& = default;
    aac::decoder::~decoder() = default;

    auto aac::decoder::make(const media::audio_stream& stream) -> std::expected<decoder, rei::error> {
        if (!aac::matches(stream)) {
            return std::unexpected(rei::error{media::error_code::invalid_argument,
                                              std::format("the stream is {}, not AAC", stream.codec)});
        }

        const auto config = detail::read_aac_config(stream.config);
        if (!config) {
            return std::unexpected(config.error());
        }

        switch (config->object_type) {
        case 2:
            break;
        case 1:
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "AAC Main is not supported, only AAC-LC",
            });
        case 3:
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "AAC SSR is not supported, only AAC-LC",
            });
        case 4:
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "AAC LTP is not supported, only AAC-LC",
            });
        case 5:
        case 29:
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "HE-AAC is not supported, only AAC-LC",
            });
        case 6:
        case 20:
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "scalable AAC is not supported, only AAC-LC",
            });
        case 17:
        case 19:
        case 23:
        case 39:
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("error-resilient AAC (object type {}) is not supported, only AAC-LC",
                            config->object_type),
            });
        case 42:
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                "xHE-AAC is not supported, only AAC-LC",
            });
        default:
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("MPEG-4 audio object type {} is not supported, only AAC-LC", config->object_type),
            });
        }

        auto bits = detail::fast_bit_reader{stream.config};
        bits.skip_far(config->position);
        auto layout = std::optional<program>{};
        if (config->channels == 0) {
            if (bits.position() + 8 < stream.config.size() * 8) {
                auto read = read_program(bits);
                if (!read) {
                    return std::unexpected(read.error());
                }

                layout = *std::move(read);
            }
        } else {
            layout = configured_program(config->channels);
            if (!layout) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("AAC channel configuration {} is reserved", config->channels),
                });
            }
        }

        if (bits.position() + 16 <= stream.config.size() * 8 && bits.bits(11) == 0x2b7) {
            auto extension = bits.bits(5);
            if (extension == 31) {
                extension = 32 + bits.bits(6);
            }
            if (extension == 5 && bits.flag()) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    "HE-AAC is not supported, only AAC-LC: the AudioSpecificConfig signals SBR",
                });
            }
        }
        if (stream.sound.rate != config->rate) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the stream's rate of {} Hz isn't its AudioSpecificConfig's {} Hz",
                            stream.sound.rate, config->rate),
            });
        }

        if (layout) {
            if (layout->layout.count != stream.sound.channels.count) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the AAC configuration's channel count of {} isn't the stream's {}",
                                layout->layout.count, stream.sound.channels.count),
                });
            }
            const auto named = !layout->tagged || layout->layout.speakers != 0;
            if (named && layout->layout.speakers != stream.sound.channels.speakers) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the AAC configuration places speakers 0x{:x}, the stream says 0x{:x}",
                                layout->layout.speakers, stream.sound.channels.speakers),
                });
            }
        }

        const auto channels = stream.sound.channels.count;
        if (channels == 0) {
            return std::unexpected(
                rei::error{media::error_code::invalid_data, "the AAC stream has no channels"});
        }

        auto frame = frame_shape{
            .length = config->length,
            .short_length = config->length / 8,
            .bands = detail::aac_bands_of(config->rate, config->length),
        };
        const auto length = frame.length;
        const auto short_length = frame.short_length;
        return decoder{std::make_unique<decoder::state>(decoder::state{
            .frame = std::move(frame),
            .layout = std::move(layout),
            .expected_channels = channels,
            .channels = std::vector<channel_state>(channels),
            .streams = std::vector<channel_stream>(channels),
            .filled = std::vector<bool>(channels),
            .long_transform = detail::aac_mdct{length, 1.0 / (static_cast<double>(length) * output_scale)},
            .short_transform =
                detail::aac_mdct{short_length, 1.0 / (static_cast<double>(short_length) * output_scale)},
        })};
    }

    auto aac::decoder::decode(std::span<const std::byte> data, std::vector<float>& into)
        -> std::expected<void, rei::error> {
        auto& state = *m_state;
        auto bits = detail::fast_bit_reader{data};
        auto seen = std::array<std::size_t, 4>{};
        std::ranges::fill(state.filled, false);

        for (auto count = 0uz;; count++) {
            if (count == most_elements || bits.overran()) {
                return truncated();
            }

            const auto kind = static_cast<element>(bits.bits(3));
            if (kind == element::end) {
                break;
            }

            switch (kind) {
            case element::single:
            case element::effects:
            case element::pair: {
                const auto tag = static_cast<std::uint8_t>(bits.bits(4));
                if (!state.layout) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "the AAC stream has no channel configuration before its first channel",
                    });
                }

                const auto& places = state.layout->places;
                const auto mono_in_stereo = kind == element::single && !state.layout->tagged &&
                                            places.size() == 1 && places[0].kind == element::pair &&
                                            seen[static_cast<std::size_t>(element::single)] == 0;
                const auto place =
                    mono_in_stereo ? std::optional{places[0]} : state.place_of(kind, tag, seen);
                if (!place) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        std::format("the AAC packet has a {} (tag {}) that its channel configuration "
                                    "doesn't place",
                                    element_name(kind), tag),
                    });
                }

                auto& left = state.streams[place->outputs[0]];
                if (kind != element::pair) {
                    if (auto read = read_stream(bits, state.frame, false, left); !read) {
                        return read;
                    }

                    state.fill_noise(left, left, false);
                    state.filled[place->outputs[0]] = true;
                    if (mono_in_stereo) {
                        seen[static_cast<std::size_t>(element::single)]++;
                        state.streams[place->outputs[1]] = left;
                        state.filled[place->outputs[1]] = true;
                    }
                    break;
                }

                auto& right = state.streams[place->outputs[1]];
                const auto common = bits.flag();
                auto mask = 0U;
                std::ranges::fill(state.joint, 0);
                if (common) {
                    if (auto read = read_window_info(bits, state.frame, left.window); !read) {
                        return read;
                    }

                    right.window = left.window;
                    mask = bits.bits(2);
                    if (mask == 3) {
                        return std::unexpected(rei::error{
                            media::error_code::invalid_data,
                            "the AAC packet uses the reserved M/S mask 3",
                        });
                    }
                    for (auto group = 0uz; group < left.window.groups; group++) {
                        for (auto band = 0uz; band < left.window.max_bands; band++) {
                            state.joint[(group * most_bands) + band] =
                                mask == 2 || (mask == 1 && bits.flag()) ? 1 : 0;
                        }
                    }
                }
                if (auto read = read_stream(bits, state.frame, common, left); !read) {
                    return read;
                }
                if (auto read = read_stream(bits, state.frame, common, right); !read) {
                    return read;
                }

                state.fill_noise(left, right, false);
                state.fill_noise(right, left, true);
                if (common) {
                    state.join(left, right, mask);
                }

                state.filled[place->outputs[0]] = true;
                state.filled[place->outputs[1]] = true;
                break;
            }
            case element::coupling:
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    "the AAC packet has a coupling channel element, which rei doesn't decode",
                });
            case element::data:
                skip_data(bits);
                break;
            case element::program: {
                auto read = read_program(bits);
                if (!read) {
                    return std::unexpected(read.error());
                }
                if (auto adopted = state.adopt(*std::move(read)); !adopted) {
                    return adopted;
                }

                break;
            }
            case element::fill:
                skip_fill(bits);
                break;
            case element::end:
                break;
            }
        }
        if (bits.overran()) {
            return truncated();
        }

        const auto channels = state.channels.size();
        for (auto channel = 0uz; channel < channels; channel++) {
            if (!state.filled[channel]) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the AAC packet lacks channel {}", channel),
                });
            }
        }

        const auto length = state.frame.length;
        into.resize(length * channels);
        auto output = std::array<float, longest_frame>{};
        auto finite = true;
        for (auto channel = 0uz; channel < channels; channel++) {
            state.synthesize(state.streams[channel], state.channels[channel], output);
            for (auto index = 0uz; index < length; index++) {
                into[(index * channels) + channel] = output[index];
                finite = finite && std::isfinite(output[index]) &&
                         std::isfinite(state.channels[channel].overlap[index]);
            }
        }
        if (!finite) {
            reset();
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the AAC packet decodes to values beyond any range",
            });
        }

        return {};
    }

    auto aac::decoder::reset() noexcept -> void {
        for (auto& channel : m_state->channels) {
            channel.overlap.fill(0.0f);
            channel.shape = 0;
        }
    }
} // namespace rei::media
