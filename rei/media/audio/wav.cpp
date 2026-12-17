#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"
#include "rei/media/audio/wav.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        constexpr auto unknown_size = std::uint64_t{0xffff'ffff};
        constexpr auto header_length = 12uz;
        constexpr auto chunk_header_length = 8uz;
        constexpr auto ds64_length = 28uz;
        constexpr auto plain_format_length = 16uz;
        constexpr auto extensible_format_length = 40uz;
        constexpr auto integer_tag = std::uint64_t{0x1};
        constexpr auto float_tag = std::uint64_t{0x3};
        constexpr auto extensible_tag = std::uint64_t{0xfffe};
        constexpr auto speaker_bits = std::uint32_t{0x3'ffff};
        constexpr auto longest_packet = std::uint64_t{1'024};
        constexpr auto largest_packet = std::uint64_t{1} << 20;
        constexpr auto guid_tail =
            std::to_array<std::uint8_t>({0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71});

        struct format {
            std::string_view codec;
            media::sound_info sound;
            std::uint8_t depth;
            std::uint64_t block;
        };

        auto number(std::span<const std::byte> bytes, bool big) noexcept -> std::uint64_t {
            auto value = std::uint64_t{};
            for (auto i = 0uz; i < bytes.size(); i++) {
                value = (value << 8) | std::to_integer<std::uint64_t>(bytes[big ? i : bytes.size() - 1 - i]);
            }

            return value;
        }

        auto is(std::span<const std::byte> bytes, std::string_view name) noexcept -> bool {
            return std::ranges::equal(bytes.first(name.size()), std::as_bytes(std::span{name}));
        }

        auto append(std::vector<std::byte>& into, std::uint64_t value, std::size_t bytes) -> void {
            for (auto i = 0uz; i < bytes; i++) {
                into.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xff));
            }
        }

        auto append(std::vector<std::byte>& into, std::string_view name) -> void {
            into.append_range(std::as_bytes(std::span{name}));
        }

        auto layout_of(std::uint64_t mask, std::uint32_t channels) noexcept -> media::channel_layout {
            auto speakers = static_cast<std::uint32_t>(mask) & speaker_bits;
            while (std::cmp_greater(std::popcount(speakers), channels)) {
                speakers &= ~std::bit_floor(speakers);
            }

            return {
                .count = channels,
                .speakers = std::cmp_equal(std::popcount(speakers), channels) ? speakers : 0,
            };
        }

        auto read_format(std::span<const std::byte> body, bool big) -> std::expected<format, rei::error> {
            const auto field = [&](std::size_t offset, std::size_t length) -> std::uint64_t {
                return number(body.subspan(offset, length), big);
            };
            if (body.size() < plain_format_length) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the fmt chunk has {} bytes, fewer than 16", body.size()),
                });
            }

            auto tag = field(0, 2);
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
                        std::format("the extensible fmt chunk has {} bytes, fewer than 40", body.size()),
                    });
                }
                if (field(28, 2) != 0 || field(30, 2) != 0x10 ||
                    !std::ranges::equal(body.subspan(32, guid_tail.size()),
                                        std::as_bytes(std::span{guid_tail}))) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        "the fmt chunk's subformat isn't one of the WAVE format tags",
                    });
                }

                tag = field(24, 4);
                valid = field(18, 2);
                layout = layout_of(field(20, 4), channels);
            }
            if (channels == 0 || rate == 0) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("the fmt chunk says {} channels at {} Hz", channels, rate),
                });
            }
            if (tag != integer_tag && tag != float_tag) {
                return std::unexpected(rei::error{
                    media::error_code::not_supported,
                    std::format("WAV format 0x{:04x} isn't one rei reads; it reads PCM (1) and float (3)",
                                tag),
                });
            }

            const auto floating = tag == float_tag;
            const auto width = block / channels;
            const auto codec = detail::pcm_codec(static_cast<std::uint32_t>(width * 8), floating, big,
                                                 floating || width > 1);
            const auto fits = floating ? bits == width * 8 : bits > 0 && bits <= width * 8;
            if (!codec || block % channels != 0 || !fits) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format(
                        "{}-bit {} samples in blocks of {} bytes for {} channels aren't PCM rei reads", bits,
                        floating ? "float" : "integer", block, channels),
                });
            }

            return format{
                .codec = *codec,
                .sound = {.rate = rate, .channels = layout},
                .depth = static_cast<std::uint8_t>(valid > 0 && valid <= bits ? valid : bits),
                .block = block,
            };
        }
    } // namespace

    struct wav::file::state {
        media::file_source source;
        std::vector<media::track_info> tracks;
        std::uint64_t data;
        std::uint64_t bytes;
        std::uint64_t block;
        std::uint64_t packet;
    };

    wav::file::file(std::shared_ptr<const file::state> state) noexcept : m_state(std::move(state)) {}

    auto wav::file::tracks() const noexcept -> std::span<const media::track_info> {
        return m_state->tracks;
    }

    auto wav::file::track(std::size_t track) const -> std::expected<wav::reader, rei::error> {
        if (track != 0) {
            return std::unexpected(detail::wrong_track("sound", track, m_state->tracks));
        }

        return wav::reader{m_state};
    }

    wav::reader::reader(std::shared_ptr<const file::state> file) noexcept : m_file(std::move(file)) {}

    auto wav::reader::rounding() noexcept -> media::ticks {
        return 0;
    }

    auto wav::reader::read() -> std::expected<std::optional<media::packet>, rei::error> {
        const auto& file = *m_file;
        const auto total = static_cast<media::ticks>(file.bytes / file.block);
        if (m_next >= total) {
            return std::nullopt;
        }

        const auto count = std::min(static_cast<media::ticks>(file.packet), total - m_next);
        auto packet = media::packet{
            .data = std::vector<std::byte>(static_cast<std::size_t>(count * file.block)),
            .time = m_next,
            .key = true,
        };
        const auto start = file.data + (static_cast<std::uint64_t>(m_next) * file.block);
        const auto read = file.source.read(start, packet.data);
        if (!read) {
            return std::unexpected(read.error());
        }
        if (*read < packet.data.size()) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("the WAV file ends at byte {}, inside its data", start + *read),
            });
        }

        m_next += count;
        return std::optional{std::move(packet)};
    }

    auto wav::reader::seek(media::ticks time) -> std::expected<void, rei::error> {
        const auto& file = *m_file;
        const auto target =
            std::clamp(time, media::ticks{}, static_cast<media::ticks>(file.bytes / file.block));
        m_next = target - (target % static_cast<media::ticks>(file.packet));
        return {};
    }

    wav::writer::writer(media::file_sink sink, std::uint64_t block, std::uint64_t data,
                        std::optional<std::uint64_t> fact) noexcept
        : m_sink(std::move(sink)), m_block(block), m_data(data), m_fact(fact), m_end(data) {}

    auto wav::writer::write(const media::packet& packet, std::size_t track)
        -> std::expected<void, rei::error> {
        if (m_closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the WAV writer is closed"});
        }
        if (track != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("there is no track {}, the WAV file has 1", track),
            });
        }
        if (packet.time != m_length) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "a WAV file holds sound without gaps or overlaps, and a packet at {} follows sound "
                    "that ends at {}",
                    packet.time, m_length),
            });
        }
        if (packet.data.size() % m_block != 0 || packet.duration.value_or(0) < 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a packet of {} bytes and {} samples isn't whole samples of {} bytes",
                            packet.data.size(), packet.duration.value_or(0), m_block),
            });
        }

        const auto whole = static_cast<media::ticks>(packet.data.size() / m_block);
        const auto length = std::min(whole, packet.duration.value_or(whole));
        const auto bytes = std::span{packet.data}.first(static_cast<std::size_t>(length) * m_block);
        if (auto written = m_sink.write(m_end, bytes); !written) {
            return written;
        }

        m_end += bytes.size();
        m_length += length;
        return {};
    }

    auto wav::writer::close() -> std::expected<void, rei::error> {
        if (m_closed) {
            return std::unexpected(
                rei::error{media::error_code::invalid_argument, "the WAV writer is closed"});
        }

        m_closed = true;
        const auto bytes = m_end - m_data;
        auto end = m_end;
        if (bytes % 2 != 0) {
            if (auto padded = m_sink.write(end, std::array{std::byte{}}); !padded) {
                return padded;
            }

            end++;
        }

        const auto riff = end - chunk_header_length;
        const auto samples = static_cast<std::uint64_t>(m_length);
        auto patches = std::vector<std::pair<std::uint64_t, std::vector<std::byte>>>{};
        const auto field = [&](std::uint64_t offset, std::uint64_t value, std::size_t length) -> void {
            auto encoded = std::vector<std::byte>{};
            append(encoded, value, length);
            patches.emplace_back(offset, std::move(encoded));
        };
        if (riff <= unknown_size) {
            field(4, riff, 4);
            field(m_data - 4, bytes, 4);
            if (m_fact) {
                field(*m_fact, std::min(samples, unknown_size), 4);
            }
        } else {
            auto ds64 = std::vector<std::byte>{};
            append(ds64, "ds64");
            append(ds64, ds64_length, 4);
            append(ds64, riff, 8);
            append(ds64, bytes, 8);
            append(ds64, samples, 8);
            append(ds64, 0, 4);
            auto magic = std::vector<std::byte>{};
            append(magic, "RF64");
            patches.emplace_back(header_length, std::move(ds64));
            patches.emplace_back(0, std::move(magic));
        }
        for (const auto& [offset, encoded] : patches) {
            if (auto written = m_sink.write(offset, encoded); !written) {
                return written;
            }
        }

        return m_sink.sync();
    }

    auto wav::name() noexcept -> std::string_view {
        return "wav";
    }

    auto wav::matches(std::span<const std::byte> head) noexcept -> bool {
        return head.size() >= header_length &&
               (is(head, "RIFF") || is(head, "RIFX") || is(head, "RF64") || is(head, "BW64")) &&
               is(head.subspan(8), "WAVE");
    }

    auto wav::open(media::file_source source) -> std::expected<wav::file, rei::error> {
        const auto size = source.size();
        if (!size) {
            return std::unexpected(size.error());
        }

        auto head = std::array<std::byte, header_length>{};
        const auto got = source.read(0, head);
        if (!got) {
            return std::unexpected(got.error());
        }
        if (*got < head.size() || !wav::matches(head)) {
            return std::unexpected(
                rei::error{media::error_code::unknown_format, "the file isn't a WAV file"});
        }

        const auto big = is(head, "RIFX");
        const auto wide = is(head, "RF64") || is(head, "BW64");
        auto riff = number(std::span{head}.subspan(4, 4), big);
        auto wide_data = std::optional<std::uint64_t>{};
        auto found = std::optional<format>{};
        auto data = std::optional<std::pair<std::uint64_t, std::uint64_t>>{};
        auto offset = std::uint64_t{header_length};
        while (!(found && data) && offset < *size && *size - offset >= chunk_header_length) {
            auto chunk = std::array<std::byte, chunk_header_length>{};
            const auto read = source.read(offset, chunk);
            if (!read) {
                return std::unexpected(read.error());
            }
            if (*read < chunk.size()) {
                break;
            }

            const auto body = offset + chunk_header_length;
            const auto available = *size - body;
            const auto length = number(std::span{chunk}.subspan(4), big);
            if (wide && offset == header_length) {
                auto fields = std::array<std::byte, ds64_length>{};
                if (!is(chunk, "ds64") || length < ds64_length) {
                    return std::unexpected(rei::error{
                        media::error_code::invalid_data,
                        "an RF64 file doesn't start with a ds64 chunk of at least 28 bytes",
                    });
                }
                if (const auto count = source.read(body, fields); !count || *count < fields.size()) {
                    return std::unexpected(count ? rei::error{media::error_code::truncated,
                                                              "the WAV file ends inside its ds64 chunk"}
                                                 : count.error());
                }

                riff = number(std::span{fields}.first(8), big);
                wide_data = number(std::span{fields}.subspan(8, 8), big);
            } else if (is(chunk, "fmt ")) {
                auto fields =
                    std::vector<std::byte>(std::min<std::uint64_t>(length, extensible_format_length));
                if (const auto count = source.read(body, fields); !count || *count < fields.size()) {
                    return std::unexpected(count ? rei::error{media::error_code::truncated,
                                                              "the WAV file ends inside its fmt chunk"}
                                                 : count.error());
                }

                auto parsed = read_format(fields, big);
                if (!parsed) {
                    return std::unexpected(std::move(parsed).error());
                }

                found = *parsed;
            } else if (is(chunk, "data")) {
                const auto stated = length == unknown_size && wide_data ? *wide_data : length;
                const auto riff_known = riff != 0 && (wide || riff != unknown_size);
                const auto unended = (length == unknown_size && !wide_data) || stated > available ||
                                     (stated == 0 && (!riff_known || riff <= body - chunk_header_length));
                data = std::pair{body, unended ? available : stated};
                if (unended) {
                    break;
                }
            }
            if (length > available) {
                break;
            }

            offset = body + length + (length % 2);
        }
        if (!found || !data) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("the WAV file ends before its {} chunk", found ? "data" : "fmt"),
            });
        }

        const auto& [codec, sound, depth, block] = *found;
        const auto bytes = data->second - (data->second % block);
        auto stream = media::audio_stream{.codec = std::string{codec}, .config = {}, .sound = sound};
        stream.depth = depth;
        stream.time_base = {.numerator = 1, .denominator = sound.rate};
        stream.duration = static_cast<media::ticks>(bytes / block);
        auto state = file::state{
            .source = std::move(source),
            .tracks = {media::track_info{.stream = std::move(stream)}},
            .data = data->first,
            .bytes = bytes,
            .block = block,
            .packet = std::clamp(largest_packet / block, std::uint64_t{1}, longest_packet),
        };
        return wav::file{std::make_shared<const file::state>(std::move(state))};
    }

    auto wav::create(media::file_sink sink, std::span<const media::track_info> tracks)
        -> std::expected<wav::writer, rei::error> {
        const auto* const stream =
            tracks.size() == 1 ? std::get_if<media::audio_stream>(&tracks.front().stream) : nullptr;
        if (stream == nullptr) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a WAV file holds one sound track, not {} tracks or a video", tracks.size()),
            });
        }

        const auto kind = detail::pcm_kind_of(stream->codec);
        if (!kind || (kind->bytes == 1 ? kind->sign : kind->big)) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("a WAV file holds unsigned 8-bit or little-endian PCM, not '{}'", stream->codec),
            });
        }

        const auto& sound = stream->sound;
        const auto channels = sound.channels.count;
        const auto block = std::uint64_t{channels} * kind->bytes;
        const auto bits = std::uint64_t{kind->bytes} * 8;
        const auto valid = std::uint64_t{stream->depth.value_or(static_cast<std::uint8_t>(bits))};
        const auto named =
            sound.channels.speakers == 0 || std::cmp_equal(std::popcount(sound.channels.speakers), channels);
        if (sound.rate == 0 || channels == 0 || !named || block > 0xffff ||
            sound.rate * block > unknown_size || valid == 0 || valid > bits) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format(
                    "{} channels (speakers 0x{:x}) of {} valid bits in {} at {} Hz don't fit a WAV file",
                    channels, sound.channels.speakers, valid, bits, sound.rate),
            });
        }
        if (stream->priming != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("a WAV file's sound can't start before 0, and the track's priming is {}",
                            stream->priming),
            });
        }

        const auto extensible = channels > 2 || (!kind->floating && bits > 16) || valid != bits ||
                                sound.channels.speakers != detail::named_layout(channels).speakers;
        const auto tag = kind->floating ? float_tag : integer_tag;
        auto format = std::vector<std::byte>{};
        append(format, extensible ? extensible_tag : tag, 2);
        append(format, channels, 2);
        append(format, sound.rate, 4);
        append(format, sound.rate * block, 4);
        append(format, block, 2);
        append(format, bits, 2);
        if (extensible) {
            append(format, extensible_format_length - plain_format_length - 2, 2);
            append(format, valid, 2);
            append(format, sound.channels.speakers, 4);
            append(format, tag, 4);
            append(format, 0, 2);
            append(format, 0x10, 2);
            format.append_range(std::as_bytes(std::span{guid_tail}));
        } else if (kind->floating) {
            append(format, 0, 2);
        }

        auto header = std::vector<std::byte>{};
        append(header, "RIFF");
        append(header, unknown_size, 4);
        append(header, "WAVE");
        append(header, "JUNK");
        append(header, ds64_length, 4);
        header.resize(header.size() + ds64_length);
        append(header, "fmt ");
        append(header, format.size(), 4);
        header.append_range(format);
        auto fact = std::optional<std::uint64_t>{};
        if (kind->floating) {
            append(header, "fact");
            append(header, 4, 4);
            fact = header.size();
            append(header, unknown_size, 4);
        }
        append(header, "data");
        append(header, unknown_size, 4);
        if (auto written = sink.write(0, header); !written) {
            return std::unexpected(std::move(written).error());
        }

        return wav::writer{std::move(sink), block, header.size(), fact};
    }
} // namespace rei::media
