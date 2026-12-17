#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/bits.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/bytes.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        constexpr auto opus_magic = std::string_view{"OpusHead"};
        constexpr auto opus_head_length = 19uz;
        constexpr auto opus_rate = 48'000U;
        constexpr auto opus_preroll = media::ticks{3'840};
        constexpr auto opus_longest = media::ticks{5'760};
        constexpr auto flac_info_length = 34uz;
        constexpr auto ac3_samples = media::ticks{1'536};
        constexpr auto ac3_block = media::ticks{256};
        constexpr auto mp3_preroll_frames = 10;
        constexpr auto longest_aac_frame = media::ticks{2'048};

        constexpr auto plain_format_length = 16uz;
        constexpr auto extensible_format_length = 40uz;
        constexpr auto integer_tag = std::uint64_t{0x1};
        constexpr auto float_tag = std::uint64_t{0x3};
        constexpr auto extensible_tag = std::uint64_t{0xfffe};
        constexpr auto guid_tail =
            std::to_array<std::uint8_t>({0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71});

        constexpr auto mp3_rates = std::to_array<std::uint32_t>({44'100, 48'000, 32'000});

        constexpr auto mp3_bitrate_tables = std::to_array<std::array<std::uint16_t, 15>>({
            {0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448},
            {0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384},
            {0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320},
            {0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256},
            {0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160},
        });

        auto aac_object_type(detail::fast_bit_reader& bits) noexcept -> std::uint8_t {
            const auto type = bits.bits(5);
            return static_cast<std::uint8_t>(type == 31 ? 32 + bits.bits(6) : type);
        }

        auto aac_rate(detail::fast_bit_reader& bits) noexcept -> std::uint32_t {
            const auto index = bits.bits(4);
            if (index == 15) {
                return bits.bits(24);
            }

            return index < detail::aac_rates.size() ? detail::aac_rates[index] : 0;
        }

        auto opus_length(std::span<const std::byte> data) noexcept -> std::optional<media::ticks> {
            constexpr auto silk = std::to_array<media::ticks>({480, 960, 1'920, 2'880});
            if (data.empty()) {
                return std::nullopt;
            }

            const auto toc = std::to_integer<std::uint32_t>(data[0]);
            const auto configuration = toc >> 3;
            const auto frame = configuration < 12   ? silk[configuration % 4]
                               : configuration < 16 ? silk[configuration % 2]
                                                    : media::ticks{120} << (configuration % 4);
            auto count = media::ticks{1};
            if ((toc & 3) == 3) {
                if (data.size() < 2) {
                    return std::nullopt;
                }

                count = std::to_integer<media::ticks>(data[1] & std::byte{0x3f});
            } else if ((toc & 3) != 0) {
                count = 2;
            }

            const auto length = frame * count;
            return length > 0 && length <= opus_longest ? std::optional{length} : std::nullopt;
        }

        auto flac_length(std::span<const std::byte> data) noexcept -> std::optional<media::ticks> {
            if (data.size() < 6 || data[0] != std::byte{0xff} ||
                (data[1] & std::byte{0xfe}) != std::byte{0xf8}) {
                return std::nullopt;
            }

            const auto code = std::to_integer<std::uint32_t>(data[2] >> 4);
            if (code == 1) {
                return 192;
            }
            if (code >= 2 && code <= 5) {
                return media::ticks{576} << (code - 2);
            }
            if (code >= 8) {
                return media::ticks{256} << (code - 8);
            }
            if (code == 0) {
                return std::nullopt;
            }

            const auto leading =
                static_cast<std::size_t>(std::countl_one(std::to_integer<std::uint8_t>(data[4])));
            const auto after = 4 + std::max(leading, 1uz);
            const auto width = code == 6 ? 1uz : 2uz;
            if (leading == 1 || leading == 8 || after + width > data.size()) {
                return std::nullopt;
            }

            auto blocks = std::to_integer<media::ticks>(data[after]);
            if (width == 2) {
                blocks = (blocks << 8) | std::to_integer<media::ticks>(data[after + 1]);
            }

            return blocks + 1;
        }

        auto ac3_length(std::span<const std::byte> data, bool enhanced) noexcept
            -> std::optional<media::ticks> {
            if (data.size() < 6 || data[0] != std::byte{0x0b} || data[1] != std::byte{0x77}) {
                return std::nullopt;
            }
            if (!enhanced) {
                return ac3_samples;
            }

            auto length = media::ticks{};
            for (auto rest = data; rest.size() >= 6;) {
                const auto high = std::to_integer<std::uint32_t>(rest[2]);
                const auto size = ((((high & 7) << 8) | std::to_integer<std::uint32_t>(rest[3])) + 1) * 2;
                const auto timing = std::to_integer<std::uint32_t>(rest[4]);
                constexpr auto blocks = std::to_array<media::ticks>({1, 2, 3, 6});
                const auto first_program = (high >> 6) != 1 && ((high >> 3) & 7) == 0;
                if (first_program) {
                    length += ac3_block * ((timing >> 6) == 3 ? 6 : blocks[(timing >> 4) & 3]);
                }
                if (size >= rest.size()) {
                    break;
                }

                rest = rest.subspan(size);
            }

            return length > 0 ? std::optional{length} : std::nullopt;
        }

        auto alac_length(std::span<const std::byte> config, std::span<const std::byte> data) noexcept
            -> std::optional<media::ticks> {
            auto bits = detail::fast_bit_reader{data};
            bits.skip(3 + 4 + 12);
            const auto partial = bits.flag();
            bits.skip(2 + 1);
            if (partial) {
                const auto length = media::ticks{bits.bits(32)};
                return bits.overran() ? std::nullopt : std::optional{length};
            }
            if (config.size() < 4 || bits.overran()) {
                return std::nullopt;
            }

            return media::ticks{detail::fast_bit_reader{config}.bits(32)};
        }

        constexpr auto aac_height_sync = 0xacU;
        constexpr auto level_height = 0U;
        constexpr auto above_height = 1U;

        using detail::aac_channel_element;
        using detail::aac_element;
        using overhead = std::array<std::uint32_t, 3>;

        auto read_group(detail::fast_bit_reader& bits, std::uint32_t count)
            -> std::vector<aac_channel_element> {
            auto group = std::vector<aac_channel_element>{};
            for (auto i = 0U; i < count; i++) {
                const auto pair = bits.flag();
                group.push_back({
                    .kind = pair ? aac_element::pair : aac_element::single,
                    .tag = static_cast<std::uint8_t>(bits.bits(4)),
                    .speakers = {},
                });
            }

            return group;
        }

        auto name_front(std::span<aac_channel_element> front) -> void {
            auto first_pair = 0uz;
            if (!front.empty() && front[0].kind == aac_element::single) {
                front[0].speakers[0] = speaker::front_center;
                first_pair = 1;
            }

            const auto pairs = front.size() - first_pair;
            for (auto i = first_pair; i < front.size(); i++) {
                if (front[i].kind != aac_element::pair || pairs > 2) {
                    continue;
                }

                const auto outer = i + 1 == front.size();
                front[i].speakers =
                    outer ? std::array{speaker::front_left, speaker::front_right}
                          : std::array{speaker::front_left_of_center, speaker::front_right_of_center};
            }
        }

        auto name_side(std::span<aac_channel_element> side) -> void {
            if (side.size() == 1 && side[0].kind == aac_element::pair) {
                side[0].speakers = {speaker::side_left, speaker::side_right};
            }
        }

        auto name_back(std::span<aac_channel_element> back) -> void {
            const auto back_pairs = std::ranges::count(back, aac_element::pair, &aac_channel_element::kind);
            auto pair = 0;
            for (auto i = 0uz; i < back.size(); i++) {
                if (back[i].kind == aac_element::pair && back_pairs <= 2) {
                    const auto outer = back_pairs == 2 && pair++ == 0;
                    back[i].speakers = outer ? std::array{speaker::side_left, speaker::side_right}
                                             : std::array{speaker::back_left, speaker::back_right};
                } else if (back[i].kind == aac_element::single && i + 1 == back.size()) {
                    back[i].speakers = {speaker::back_center, 0};
                }
            }
        }

        auto name_above(std::span<aac_channel_element> above, const overhead& names) -> void {
            const auto [center, left, right] = names;
            if (above.size() == 1 && above[0].kind == aac_element::single) {
                above[0].speakers[0] = center;
            } else if (above.size() == 1) {
                above[0].speakers = {left, right};
            } else if (above.size() == 2 && above[0].kind == aac_element::single &&
                       above[1].kind == aac_element::pair) {
                above[0].speakers[0] = center;
                above[1].speakers = {left, right};
            }
        }

        template <typename NamingType>
        auto name_at_heights(std::vector<aac_channel_element>& group, std::span<const std::uint32_t> heights,
                             NamingType name_level, std::optional<overhead> above) -> void {
            for (const auto height : {level_height, above_height}) {
                auto chosen = std::vector<aac_channel_element>{};
                for (auto i = 0uz; i < group.size(); i++) {
                    if (heights[i] == height) {
                        chosen.push_back(group[i]);
                    }
                }
                if (height == level_height) {
                    name_level(chosen);
                } else if (above) {
                    name_above(chosen, *above);
                }

                auto next = chosen.begin();
                for (auto i = 0uz; i < group.size(); i++) {
                    if (heights[i] == height) {
                        group[i].speakers = next->speakers;
                        next++;
                    }
                }
            }
        }
    } // namespace

    auto detail::pcm_kind_of(std::string_view codec) noexcept -> std::optional<detail::pcm_kind> {
        const auto kind = std::ranges::find(detail::pcm_kinds, codec, &detail::pcm_kind::codec);
        return kind != detail::pcm_kinds.end() ? std::optional{*kind} : std::nullopt;
    }

    auto detail::pcm_codec(std::uint32_t bits, bool floating, bool big, bool sign) noexcept
        -> std::optional<std::string_view> {
        const auto bytes = (bits + 7) / 8;
        const auto kind =
            std::ranges::find_if(detail::pcm_kinds, [&](const detail::pcm_kind& candidate) -> bool {
                return candidate.bytes == bytes && candidate.floating == floating && candidate.sign == sign &&
                       (candidate.big == big || bytes == 1);
            });
        return kind != detail::pcm_kinds.end() ? std::optional{kind->codec} : std::nullopt;
    }

    auto detail::read_wave_format(std::span<const std::byte> body, bool big, std::string_view where)
        -> std::expected<detail::wave_format, rei::error> {
        constexpr auto extension_at = 18uz;
        constexpr auto speaker_bits = std::uint32_t{0x3'ffff};
        const auto field = [&](std::size_t offset, std::size_t length) -> std::uint64_t {
            auto value = std::uint64_t{};
            for (auto i = 0uz; i < length; i++) {
                value =
                    (value << 8) | std::to_integer<std::uint64_t>(body[offset + (big ? i : length - 1 - i)]);
            }

            return value;
        };
        if (body.size() < plain_format_length) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the {} has {} bytes, fewer than 16", where, body.size()),
            });
        }

        auto tag = static_cast<std::uint32_t>(field(0, 2));
        const auto channels = static_cast<std::uint32_t>(field(2, 2));
        const auto rate = static_cast<std::uint32_t>(field(4, 4));
        const auto block = field(12, 2);
        const auto bits = field(14, 2);
        auto valid = bits;
        auto layout = detail::named_layout(channels);
        if (tag == extensible_tag) {
            if (body.size() < extensible_format_length) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the extensible {} has {} bytes, fewer than 40", where, body.size()),
                });
            }
            if (field(28, 2) != 0 || field(30, 2) != 0x10 ||
                !std::ranges::equal(body.subspan(32, guid_tail.size()),
                                    std::as_bytes(std::span{guid_tail}))) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("the {}'s subformat isn't one of the WAVE format tags", where),
                });
            }

            tag = static_cast<std::uint32_t>(field(24, 4));
            valid = field(18, 2);
            auto speakers = static_cast<std::uint32_t>(field(20, 4)) & speaker_bits;
            while (std::cmp_greater(std::popcount(speakers), channels)) {
                speakers &= ~std::bit_floor(speakers);
            }
            layout = {
                .count = channels,
                .speakers = std::cmp_equal(std::popcount(speakers), channels) ? speakers : 0,
            };
        }
        if (channels == 0 || rate == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the {} says {} channels at {} Hz", where, channels, rate),
            });
        }

        auto format = detail::wave_format{
            .tag = tag,
            .sound = {.rate = rate, .channels = layout},
            .codec = std::nullopt,
            .depth = std::nullopt,
            .block = block,
            .extension = body.size() > extension_at
                             ? body.subspan(extension_at,
                                            std::min<std::size_t>(field(16, 2), body.size() - extension_at))
                             : std::span<const std::byte>{},
        };
        if (tag != integer_tag && tag != float_tag) {
            return format;
        }

        const auto floating = tag == float_tag;
        const auto width = block / channels;
        format.codec =
            detail::pcm_codec(static_cast<std::uint32_t>(width * 8), floating, big, floating || width > 1);
        const auto fits = floating ? bits == width * 8 : bits > 0 && bits <= width * 8;
        if (!format.codec || block % channels != 0 || !fits) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("{}-bit {} samples in blocks of {} bytes for {} channels aren't PCM rei reads",
                            bits, floating ? "float" : "integer", block, channels),
            });
        }

        format.depth = static_cast<std::uint8_t>(valid > 0 && valid <= bits ? valid : bits);
        return format;
    }

    auto detail::write_wave_format(const detail::pcm_kind& kind, const media::sound_info& sound,
                                   std::uint64_t valid_bits) -> std::vector<std::byte> {
        const auto channels = sound.channels.count;
        const auto block = std::uint64_t{channels} * kind.bytes;
        const auto bits = std::uint64_t{kind.bytes} * 8;
        const auto extensible = channels > 2 || (!kind.floating && bits > 16) || valid_bits != bits ||
                                sound.channels.speakers != detail::named_layout(channels).speakers;
        const auto tag = kind.floating ? float_tag : integer_tag;

        auto format = std::vector<std::byte>{};
        detail::append_little_endian(format, extensible ? extensible_tag : tag, 2);
        detail::append_little_endian(format, channels, 2);
        detail::append_little_endian(format, sound.rate, 4);
        detail::append_little_endian(format, sound.rate * block, 4);
        detail::append_little_endian(format, block, 2);
        detail::append_little_endian(format, bits, 2);
        if (extensible) {
            detail::append_little_endian(format, extensible_format_length - plain_format_length - 2, 2);
            detail::append_little_endian(format, valid_bits, 2);
            detail::append_little_endian(format, sound.channels.speakers, 4);
            detail::append_little_endian(format, tag, 4);
            detail::append_little_endian(format, 0, 2);
            detail::append_little_endian(format, 0x10, 2);
            format.append_range(std::as_bytes(std::span{guid_tail}));
        } else if (kind.floating) {
            detail::append_little_endian(format, 0, 2);
        }

        return format;
    }

    auto detail::read_aac_config(std::span<const std::byte> config)
        -> std::expected<detail::aac_config, rei::error> {
        auto bits = detail::fast_bit_reader{config};
        auto read = detail::aac_config{.object_type = aac_object_type(bits), .rate = aac_rate(bits)};
        read.channels = static_cast<std::uint8_t>(bits.bits(4));
        auto core = read.object_type;
        if (read.object_type == 5 || read.object_type == 29) {
            read.extended_rate = aac_rate(bits);
            core = aac_object_type(bits);
        }
        if (core >= 1 && core <= 4) {
            read.length = bits.flag() ? 960 : 1'024;
            if (bits.flag()) {
                bits.skip(14);
            }

            bits.skip(1);
        }
        if (bits.overran()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the AudioSpecificConfig ends early",
            });
        }
        if (read.rate == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the AudioSpecificConfig has a reserved sample rate",
            });
        }

        read.position = bits.position();
        return read;
    }

    auto detail::write_aac_config(const media::sound_info& info)
        -> std::expected<std::vector<std::byte>, rei::error> {
        const auto rate = std::ranges::find(detail::aac_rates, info.rate);
        auto configuration = std::optional<std::uint32_t>{};
        for (auto i = std::uint32_t{1}; i <= 12; i++) {
            if (detail::aac_layout(i) == info.channels) {
                configuration = i;
            }
        }
        if (rate == detail::aac_rates.end() || !configuration) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("AAC has no configuration for {} channels (speakers 0x{:x}) at {} Hz",
                            info.channels.count, info.channels.speakers, info.rate),
            });
        }

        auto config = std::vector<std::byte>{};
        auto bits = detail::bit_writer{config};
        bits.bits(2, 5);
        bits.bits(static_cast<std::uint32_t>(rate - detail::aac_rates.begin()), 4);
        bits.bits(*configuration, 4);
        bits.bits(0, 3);
        return config;
    }

    auto detail::read_aac_program(detail::fast_bit_reader& bits)
        -> std::expected<std::vector<detail::aac_channel_element>, rei::error> {
        bits.skip(4 + 2 + 4);
        const auto fronts = bits.bits(4);
        const auto sides = bits.bits(4);
        const auto backs = bits.bits(4);
        const auto effects = bits.bits(2);
        const auto data = bits.bits(3);
        const auto couplings = bits.bits(4);
        if (bits.flag()) {
            bits.skip(4);
        }
        if (bits.flag()) {
            bits.skip(4);
        }
        if (bits.flag()) {
            bits.skip(3);
        }

        auto front = read_group(bits, fronts);
        auto side = read_group(bits, sides);
        auto back = read_group(bits, backs);
        auto low = std::vector<aac_channel_element>{};
        for (auto i = 0U; i < effects; i++) {
            low.push_back({
                .kind = aac_element::effects,
                .tag = static_cast<std::uint8_t>(bits.bits(4)),
                .speakers = {i == 0 ? speaker::low_frequency : 0, 0},
            });
        }

        bits.skip_far(4uz * data);
        bits.skip_far(5uz * couplings);
        bits.align();
        const auto comment = 8uz * bits.bits(8);
        const auto placed = fronts + sides + backs;
        auto heights = std::vector<std::uint32_t>(placed, level_height);
        const auto described = 8uz + (8uz * (((2uz * placed) + 7) / 8)) + 8uz;
        auto used = 0uz;
        if (comment >= described && bits.bits(8) == aac_height_sync) {
            for (auto& height : heights) {
                height = bits.bits(2);
            }

            bits.align();
            bits.skip(8);
            used = described;
        } else if (comment >= 8) {
            used = 8;
        }

        bits.skip_far(comment - used);
        if (bits.overran()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the AAC program config element ends early",
            });
        }

        const auto all_heights = std::span{heights};
        name_at_heights(
            front, all_heights.first(fronts), name_front,
            overhead{speaker::top_front_center, speaker::top_front_left, speaker::top_front_right});
        name_at_heights(side, all_heights.subspan(fronts, sides), name_side, std::nullopt);
        name_at_heights(back, all_heights.last(backs), name_back,
                        overhead{speaker::top_back_center, speaker::top_back_left, speaker::top_back_right});

        auto elements = std::vector<aac_channel_element>{};
        elements.append_range(front);
        elements.append_range(side);
        elements.append_range(back);
        elements.append_range(low);
        if (elements.empty()) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the AAC program config element places no channels",
            });
        }

        return elements;
    }

    auto detail::aac_program_layout(std::span<const std::byte> config)
        -> std::optional<media::channel_layout> {
        const auto read = detail::read_aac_config(config);
        if (!read || read->channels != 0) {
            return std::nullopt;
        }

        auto bits = detail::fast_bit_reader{config};
        bits.skip_far(read->position);
        const auto elements = detail::read_aac_program(bits);
        if (!elements) {
            return std::nullopt;
        }

        auto layout = media::channel_layout{.count = 0, .speakers = 0};
        for (const auto& element : *elements) {
            const auto width = element.kind == aac_element::pair ? 2uz : 1uz;
            for (const auto speaker : std::span{element.speakers}.first(width)) {
                if (speaker == 0 || (layout.speakers & speaker) != 0) {
                    return std::nullopt;
                }

                layout.speakers |= speaker;
            }

            layout.count += static_cast<std::uint32_t>(width);
        }

        return layout;
    }

    auto detail::read_opus_head(std::span<const std::byte> config)
        -> std::expected<detail::opus_head, rei::error> {
        if (config.size() < opus_head_length ||
            !std::ranges::equal(config.first(opus_magic.size()), std::as_bytes(std::span{opus_magic}))) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the OpusHead record is damaged",
            });
        }
        if ((config[8] & std::byte{0xf0}) != std::byte{}) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the OpusHead record has version {}", std::to_integer<std::uint32_t>(config[8])),
            });
        }

        auto read = detail::opus_head{
            .channels = std::to_integer<std::uint8_t>(config[9]),
            .pre_skip = static_cast<std::uint16_t>(little_endian(config.subspan(10, 2))),
            .input_rate = static_cast<std::uint32_t>(little_endian(config.subspan(12, 4))),
            .gain = static_cast<std::int16_t>(little_endian(config.subspan(16, 2))),
            .family = std::to_integer<std::uint8_t>(config[18]),
        };
        if (read.channels == 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the OpusHead record has no channels",
            });
        }
        if (read.family == 0) {
            if (read.channels > 2) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the OpusHead record has more than two channels and no mapping",
                });
            }

            read.coupled = read.channels - 1;
            return read;
        }
        if (config.size() < opus_head_length + 2 + read.channels) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the OpusHead record ends inside its channel mapping",
            });
        }

        read.streams = std::to_integer<std::uint8_t>(config[19]);
        read.coupled = std::to_integer<std::uint8_t>(config[20]);
        if (read.streams == 0 || read.coupled > read.streams || read.streams + read.coupled > 255) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the OpusHead record has a channel mapping of impossible streams",
            });
        }
        if (read.family == 3) {
            const auto matrix = 2uz * read.channels * (read.streams + read.coupled);
            if (config.size() < opus_head_length + 2 + matrix) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the OpusHead record ends inside its demixing matrix",
                });
            }

            return read;
        }
        for (auto i = 0uz; i < read.channels; i++) {
            read.mapping[i] = std::to_integer<std::uint8_t>(config[opus_head_length + 2 + i]);
            if (read.mapping[i] != 255 && read.mapping[i] >= read.streams + read.coupled) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    "the OpusHead record maps a channel to a stream it doesn't have",
                });
            }
        }

        return read;
    }

    auto detail::opus_layout(const detail::opus_head& head) noexcept -> media::channel_layout {
        return head.family <= 1 ? detail::named_layout(head.channels)
                                : media::channel_layout{.count = head.channels, .speakers = 0};
    }

    auto detail::write_opus_head(const detail::opus_head& head) -> std::vector<std::byte> {
        auto config = std::vector<std::byte>{};
        config.append_range(std::as_bytes(std::span{opus_magic}));
        append_little_endian(config, 1, 1);
        append_little_endian(config, head.channels, 1);
        append_little_endian(config, head.pre_skip, 2);
        append_little_endian(config, head.input_rate, 4);
        append_little_endian(config, static_cast<std::uint16_t>(head.gain), 2);
        append_little_endian(config, head.family, 1);
        if (head.family != 0) {
            append_little_endian(config, head.streams, 1);
            append_little_endian(config, head.coupled, 1);
            for (const auto channel : std::span{head.mapping}.first(head.channels)) {
                append_little_endian(config, channel, 1);
            }
        }

        return config;
    }

    auto detail::read_flac_info(std::span<const std::byte> config)
        -> std::expected<detail::flac_info, rei::error> {
        if (config.size() < flac_info_length) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the STREAMINFO record is shorter than 34 bytes",
            });
        }

        auto bits = detail::fast_bit_reader{config};
        auto read = detail::flac_info{
            .smallest_block = static_cast<std::uint16_t>(bits.bits(16)),
            .largest_block = static_cast<std::uint16_t>(bits.bits(16)),
            .smallest_frame = bits.bits(24),
            .largest_frame = bits.bits(24),
            .rate = bits.bits(20),
            .channels = static_cast<std::uint8_t>(bits.bits(3) + 1),
            .depth = static_cast<std::uint8_t>(bits.bits(5) + 1),
        };
        read.samples = std::uint64_t{bits.bits(4)} << 32;
        read.samples |= bits.bits(32);
        std::ranges::copy(config.subspan(18, read.md5.size()), read.md5.begin());
        if (read.rate == 0 || read.largest_block < 16 || read.smallest_block > read.largest_block) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                "the STREAMINFO record has an impossible rate or block size",
            });
        }

        return read;
    }

    auto detail::write_flac_info(const detail::flac_info& info) -> std::vector<std::byte> {
        auto config = std::vector<std::byte>{};
        auto bits = detail::bit_writer{config};
        bits.bits(info.smallest_block, 16);
        bits.bits(info.largest_block, 16);
        bits.bits(info.smallest_frame, 24);
        bits.bits(info.largest_frame, 24);
        bits.bits(info.rate, 20);
        bits.bits(info.channels - 1U, 3);
        bits.bits(info.depth - 1U, 5);
        bits.bits(static_cast<std::uint32_t>(info.samples >> 32), 4);
        bits.bits(static_cast<std::uint32_t>(info.samples), 32);
        config.append_range(info.md5);
        return config;
    }

    auto detail::read_mp3_header(std::span<const std::byte> bytes) noexcept
        -> std::optional<detail::mp3_header> {
        if (bytes.size() < 4) {
            return std::nullopt;
        }

        auto bits = detail::fast_bit_reader{bytes.first(4)};
        const auto sync = bits.bits(11);
        const auto version = bits.bits(2);
        const auto layer = bits.bits(2);
        auto read = detail::mp3_header{
            .version = static_cast<std::uint8_t>(version == 3   ? 1
                                                 : version == 2 ? 2
                                                                : 3),
            .layer = static_cast<std::uint8_t>(4 - layer),
            .checksum = !bits.flag(),
            .bitrate_index = static_cast<std::uint8_t>(bits.bits(4)),
            .rate_index = static_cast<std::uint8_t>(bits.bits(2)),
        };
        if (sync != 0x7ff || version == 1 || layer == 0 || read.bitrate_index == 15 || read.rate_index == 3) {
            return std::nullopt;
        }

        read.padding = bits.flag();
        read.private_bit = bits.flag();
        read.mode = static_cast<std::uint8_t>(bits.bits(2));
        read.mode_extension = static_cast<std::uint8_t>(bits.bits(2));
        read.copyright = bits.flag();
        read.original = bits.flag();
        read.emphasis = static_cast<std::uint8_t>(bits.bits(2));
        if (read.emphasis == 2 || (read.version == 3 && read.layer != 3)) {
            return std::nullopt;
        }

        read.channels = read.mode == 3 ? 1 : 2;
        read.bitrate = detail::mp3_bitrates(read.version, read.layer)[read.bitrate_index] * 1'000U;
        read.rate = mp3_rates[read.rate_index] >> (read.version - 1);
        read.samples = read.layer == 1 ? 384 : read.layer == 3 && read.version != 1 ? 576 : 1'152;
        if (read.bitrate == 0) {
            return read;
        }

        read.size = read.layer == 1 ? ((12 * read.bitrate / read.rate) + (read.padding ? 1 : 0)) * 4
                                    : (read.samples / 8 * read.bitrate / read.rate) + (read.padding ? 1 : 0);
        return read;
    }

    auto detail::mp3_bitrates(std::uint8_t version, std::uint8_t layer) noexcept
        -> std::span<const std::uint16_t, 15> {
        if (version == 1) {
            return mp3_bitrate_tables[layer - 1U];
        }

        return mp3_bitrate_tables[layer == 1 ? 3 : 4];
    }

    auto detail::named_layout(std::uint32_t channels) noexcept -> media::channel_layout {
        constexpr auto speakers =
            std::to_array<std::uint32_t>({0, 0x4, 0x3, 0x7, 0x33, 0x37, 0x3f, 0x70f, 0x63f});
        return {.count = channels, .speakers = channels < speakers.size() ? speakers[channels] : 0};
    }

    auto detail::alac_layout(std::uint32_t channels) noexcept -> media::channel_layout {
        constexpr auto speakers =
            std::to_array<std::uint32_t>({0, 0x4, 0x3, 0x7, 0x107, 0x37, 0x3f, 0x70f, 0x6cf});
        return channels < speakers.size()
                   ? media::channel_layout{.count = channels, .speakers = speakers[channels]}
                   : detail::named_layout(channels);
    }

    auto detail::aac_layout(std::uint32_t configuration) noexcept -> std::optional<media::channel_layout> {
        switch (configuration) {
        case 1:
            return media::mono;
        case 2:
            return media::stereo;
        case 3:
            return media::channel_layout{.count = 3, .speakers = 0x7};
        case 4:
            return media::channel_layout{.count = 4, .speakers = 0x107};
        case 5:
            return media::channel_layout{.count = 5, .speakers = 0x37};
        case 6:
            return media::surround_5_1;
        case 7:
            return media::channel_layout{.count = 8, .speakers = 0xff};
        case 11:
            return media::channel_layout{.count = 7, .speakers = 0x13f};
        case 12:
            return media::surround_7_1;
        default:
            return std::nullopt;
        }
    }

    auto detail::packet_length(const media::audio_stream& stream, std::span<const std::byte> data) noexcept
        -> std::optional<media::ticks> {
        const auto codec = std::string_view{stream.codec};
        if (const auto kind = detail::pcm_kind_of(codec)) {
            const auto sample = std::size_t{kind->bytes} * stream.sound.channels.count;
            return sample > 0 ? std::optional{static_cast<media::ticks>(data.size() / sample)} : std::nullopt;
        }
        if (codec == "opus") {
            return opus_length(data);
        }
        if (codec == "aac") {
            return detail::read_aac_config(stream.config)
                .transform([&](const detail::aac_config& config) -> std::optional<media::ticks> {
                    return config.length.transform([&](std::uint32_t length) -> media::ticks {
                        return media::ticks{length} * stream.sound.rate / config.rate;
                    });
                })
                .value_or(std::nullopt);
        }
        if (codec == "flac") {
            return flac_length(data);
        }
        if (codec == "mp3" || codec == "mp2" || codec == "mp1") {
            return detail::read_mp3_header(data).transform(
                [](const detail::mp3_header& header) -> media::ticks { return header.samples; });
        }
        if (codec == "ac3" || codec == "eac3") {
            return ac3_length(data, codec == "eac3");
        }
        if (codec == "alac") {
            return alac_length(stream.config, data);
        }

        return std::nullopt;
    }

    auto detail::preroll_of(const media::audio_stream& stream) noexcept -> media::ticks {
        const auto codec = std::string_view{stream.codec};
        if (codec == "opus") {
            return opus_preroll * stream.sound.rate / opus_rate;
        }
        if (codec == "aac") {
            return detail::packet_length(stream, {}).value_or(longest_aac_frame);
        }
        if (codec == "mp3") {
            return media::ticks{1'152} * mp3_preroll_frames;
        }
        if (codec == "ac3" || codec == "eac3") {
            return ac3_samples;
        }

        return 0;
    }
} // namespace rei::media
