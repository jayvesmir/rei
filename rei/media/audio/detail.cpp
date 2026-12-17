#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/bits.hpp"
#include "rei/media/audio/detail.hpp"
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

        constexpr auto pcm_kinds = std::to_array<detail::pcm_kind>({
            {.codec = "pcm_u8", .bytes = 1, .floating = false, .big = false, .sign = false},
            {.codec = "pcm_s8", .bytes = 1, .floating = false, .big = false, .sign = true},
            {.codec = "pcm_s16le", .bytes = 2, .floating = false, .big = false, .sign = true},
            {.codec = "pcm_s16be", .bytes = 2, .floating = false, .big = true, .sign = true},
            {.codec = "pcm_s24le", .bytes = 3, .floating = false, .big = false, .sign = true},
            {.codec = "pcm_s24be", .bytes = 3, .floating = false, .big = true, .sign = true},
            {.codec = "pcm_s32le", .bytes = 4, .floating = false, .big = false, .sign = true},
            {.codec = "pcm_s32be", .bytes = 4, .floating = false, .big = true, .sign = true},
            {.codec = "pcm_f32le", .bytes = 4, .floating = true, .big = false, .sign = true},
            {.codec = "pcm_f32be", .bytes = 4, .floating = true, .big = true, .sign = true},
            {.codec = "pcm_f64le", .bytes = 8, .floating = true, .big = false, .sign = true},
            {.codec = "pcm_f64be", .bytes = 8, .floating = true, .big = true, .sign = true},
        });

        constexpr auto aac_rates = std::to_array<std::uint32_t>({
            96'000,
            88'200,
            64'000,
            48'000,
            44'100,
            32'000,
            24'000,
            22'050,
            16'000,
            12'000,
            11'025,
            8'000,
            7'350,
        });

        constexpr auto mp3_rates = std::to_array<std::uint32_t>({44'100, 48'000, 32'000});

        constexpr auto mp3_bitrates = std::to_array<std::array<std::uint16_t, 15>>({
            {0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448},
            {0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384},
            {0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320},
            {0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256},
            {0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160},
        });

        auto invalid(std::string_view what) -> std::unexpected<rei::error> {
            return std::unexpected(rei::error{media::error_code::invalid_data, std::string{what}});
        }

        auto little_endian(std::span<const std::byte> bytes, std::size_t offset, std::size_t width) noexcept
            -> std::uint32_t {
            auto value = std::uint32_t{};
            for (auto i = width; i > 0; i--) {
                value = (value << 8) | std::to_integer<std::uint32_t>(bytes[offset + i - 1]);
            }

            return value;
        }

        auto append_little_endian(std::vector<std::byte>& into, std::uint32_t value, std::size_t width)
            -> void {
            for (auto i = 0uz; i < width; i++) {
                into.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xff));
            }
        }

        auto aac_object_type(detail::fast_bit_reader& bits) noexcept -> std::uint8_t {
            const auto type = bits.bits(5);
            return static_cast<std::uint8_t>(type == 31 ? 32 + bits.bits(6) : type);
        }

        auto aac_rate(detail::fast_bit_reader& bits) noexcept -> std::uint32_t {
            const auto index = bits.bits(4);
            if (index == 15) {
                return bits.bits(24);
            }

            return index < aac_rates.size() ? aac_rates[index] : 0;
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
    } // namespace

    auto detail::pcm_kind_of(std::string_view codec) noexcept -> std::optional<detail::pcm_kind> {
        const auto kind = std::ranges::find(pcm_kinds, codec, &detail::pcm_kind::codec);
        return kind != pcm_kinds.end() ? std::optional{*kind} : std::nullopt;
    }

    auto detail::pcm_codec(std::uint32_t bits, bool floating, bool big, bool sign) noexcept
        -> std::optional<std::string_view> {
        const auto bytes = (bits + 7) / 8;
        const auto kind = std::ranges::find_if(pcm_kinds, [&](const detail::pcm_kind& candidate) -> bool {
            return candidate.bytes == bytes && candidate.floating == floating && candidate.sign == sign &&
                   (candidate.big == big || bytes == 1);
        });
        return kind != pcm_kinds.end() ? std::optional{kind->codec} : std::nullopt;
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
            return invalid("the AudioSpecificConfig ends early");
        }
        if (read.rate == 0) {
            return invalid("the AudioSpecificConfig has a reserved sample rate");
        }

        read.position = bits.position();
        return read;
    }

    auto detail::write_aac_config(const media::sound_info& info)
        -> std::expected<std::vector<std::byte>, rei::error> {
        const auto rate = std::ranges::find(aac_rates, info.rate);
        auto configuration = std::optional<std::uint32_t>{};
        for (auto i = std::uint32_t{1}; i <= 12; i++) {
            if (detail::aac_layout(i) == info.channels) {
                configuration = i;
            }
        }
        if (rate == aac_rates.end() || !configuration) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("AAC has no configuration for {} channels (speakers 0x{:x}) at {} Hz",
                            info.channels.count, info.channels.speakers, info.rate),
            });
        }

        auto config = std::vector<std::byte>{};
        auto bits = detail::bit_writer{config};
        bits.bits(2, 5);
        bits.bits(static_cast<std::uint32_t>(rate - aac_rates.begin()), 4);
        bits.bits(*configuration, 4);
        bits.bits(0, 3);
        return config;
    }

    auto detail::read_opus_head(std::span<const std::byte> config)
        -> std::expected<detail::opus_head, rei::error> {
        if (config.size() < opus_head_length ||
            !std::ranges::equal(config.first(opus_magic.size()), std::as_bytes(std::span{opus_magic}))) {
            return invalid("the OpusHead record is damaged");
        }
        if ((config[8] & std::byte{0xf0}) != std::byte{}) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("the OpusHead record has version {}", std::to_integer<std::uint32_t>(config[8])),
            });
        }

        auto read = detail::opus_head{
            .channels = std::to_integer<std::uint8_t>(config[9]),
            .pre_skip = static_cast<std::uint16_t>(little_endian(config, 10, 2)),
            .input_rate = little_endian(config, 12, 4),
            .gain = static_cast<std::int16_t>(little_endian(config, 16, 2)),
            .family = std::to_integer<std::uint8_t>(config[18]),
        };
        if (read.channels == 0) {
            return invalid("the OpusHead record has no channels");
        }
        if (read.family == 0) {
            if (read.channels > 2) {
                return invalid("the OpusHead record has more than two channels and no mapping");
            }

            read.coupled = read.channels - 1;
            return read;
        }
        if (config.size() < opus_head_length + 2 + read.channels) {
            return invalid("the OpusHead record ends inside its channel mapping");
        }

        read.streams = std::to_integer<std::uint8_t>(config[19]);
        read.coupled = std::to_integer<std::uint8_t>(config[20]);
        if (read.streams == 0 || read.coupled > read.streams || read.streams + read.coupled > 255) {
            return invalid("the OpusHead record has a channel mapping of impossible streams");
        }
        if (read.family == 3) {
            const auto matrix = 2uz * read.channels * (read.streams + read.coupled);
            if (config.size() < opus_head_length + 2 + matrix) {
                return invalid("the OpusHead record ends inside its demixing matrix");
            }

            return read;
        }
        for (auto i = 0uz; i < read.channels; i++) {
            read.mapping[i] = std::to_integer<std::uint8_t>(config[opus_head_length + 2 + i]);
            if (read.mapping[i] != 255 && read.mapping[i] >= read.streams + read.coupled) {
                return invalid("the OpusHead record maps a channel to a stream it doesn't have");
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
            return invalid("the STREAMINFO record is shorter than 34 bytes");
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
            return invalid("the STREAMINFO record has an impossible rate or block size");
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
        const auto unprotected = bits.flag();
        const auto bitrate = bits.bits(4);
        const auto rate = bits.bits(2);
        if (sync != 0x7ff || version == 1 || layer == 0 || bitrate == 0 || bitrate == 15 || rate == 3) {
            return std::nullopt;
        }

        auto read = detail::mp3_header{
            .version = static_cast<std::uint8_t>(version == 3   ? 1
                                                 : version == 2 ? 2
                                                                : 3),
            .layer = static_cast<std::uint8_t>(4 - layer),
            .checksum = !unprotected,
        };
        read.padding = bits.flag();
        bits.skip(1);
        read.mode = static_cast<std::uint8_t>(bits.bits(2));
        read.mode_extension = static_cast<std::uint8_t>(bits.bits(2));
        read.channels = read.mode == 3 ? 1 : 2;

        const auto first = read.version == 1;
        const auto table = first ? read.layer - 1U : read.layer == 1 ? 3U : 4U;
        read.bitrate = mp3_bitrates[table][bitrate] * 1'000U;
        read.rate = mp3_rates[rate] >> (read.version - 1);
        read.samples = read.layer == 1 ? 384 : read.layer == 3 && !first ? 576 : 1'152;
        read.size = read.layer == 1 ? ((12 * read.bitrate / read.rate) + (read.padding ? 1 : 0)) * 4
                                    : (read.samples / 8 * read.bitrate / read.rate) + (read.padding ? 1 : 0);
        return read;
    }

    auto detail::named_layout(std::uint32_t channels) noexcept -> media::channel_layout {
        constexpr auto speakers =
            std::to_array<std::uint32_t>({0, 0x4, 0x3, 0x7, 0x33, 0x37, 0x3f, 0x70f, 0x63f});
        return {.count = channels, .speakers = channels < speakers.size() ? speakers[channels] : 0};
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
                    return media::ticks{config.length} * stream.sound.rate / config.rate;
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
            return detail::packet_length(stream, {}).value_or(0);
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
