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
#include "rei/media/bytes.hpp"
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
        constexpr auto longest_packet = std::uint64_t{1'024};
        constexpr auto largest_packet = std::uint64_t{1} << 20;
        constexpr auto guid_tail =
            std::to_array<std::uint8_t>({0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71});

        auto number(std::span<const std::byte> bytes, bool big) noexcept -> std::uint64_t {
            return big ? detail::big_endian(bytes) : detail::little_endian(bytes);
        }

        auto append(std::vector<std::byte>& into, std::string_view name) -> void {
            into.append_range(std::as_bytes(std::span{name}));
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
            detail::append_little_endian(encoded, value, length);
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
            detail::append_little_endian(ds64, ds64_length, 4);
            detail::append_little_endian(ds64, riff, 8);
            detail::append_little_endian(ds64, bytes, 8);
            detail::append_little_endian(ds64, samples, 8);
            detail::append_little_endian(ds64, 0, 4);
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
               (detail::begins_with(head, "RIFF") || detail::begins_with(head, "RIFX") ||
                detail::begins_with(head, "RF64") || detail::begins_with(head, "BW64")) &&
               detail::begins_with(head.subspan(8), "WAVE");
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

        const auto big = detail::begins_with(head, "RIFX");
        const auto wide = detail::begins_with(head, "RF64") || detail::begins_with(head, "BW64");
        auto riff = number(std::span{head}.subspan(4, 4), big);
        auto wide_data = std::optional<std::uint64_t>{};
        auto found = std::optional<detail::wave_format>{};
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
                if (!detail::begins_with(chunk, "ds64") || length < ds64_length) {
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
            } else if (detail::begins_with(chunk, "fmt ")) {
                auto fields =
                    std::vector<std::byte>(std::min<std::uint64_t>(length, extensible_format_length));
                if (const auto count = source.read(body, fields); !count || *count < fields.size()) {
                    return std::unexpected(count ? rei::error{media::error_code::truncated,
                                                              "the WAV file ends inside its fmt chunk"}
                                                 : count.error());
                }

                auto parsed = detail::read_wave_format(fields, big, "fmt chunk");
                if (!parsed) {
                    return std::unexpected(std::move(parsed).error());
                }
                if (!parsed->codec) {
                    return std::unexpected(rei::error{
                        media::error_code::not_supported,
                        std::format("WAV format 0x{:04x} isn't one rei reads; it reads PCM (1) and float (3)",
                                    parsed->tag),
                    });
                }

                found = *parsed;
            } else if (detail::begins_with(chunk, "data")) {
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

        const auto& sound = found->sound;
        const auto block = found->block;
        const auto bytes = data->second - (data->second % block);
        auto stream = media::audio_stream{.codec = std::string{*found->codec}, .config = {}, .sound = sound};
        stream.depth = found->depth;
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
        detail::append_little_endian(format, extensible ? extensible_tag : tag, 2);
        detail::append_little_endian(format, channels, 2);
        detail::append_little_endian(format, sound.rate, 4);
        detail::append_little_endian(format, sound.rate * block, 4);
        detail::append_little_endian(format, block, 2);
        detail::append_little_endian(format, bits, 2);
        if (extensible) {
            detail::append_little_endian(format, extensible_format_length - plain_format_length - 2, 2);
            detail::append_little_endian(format, valid, 2);
            detail::append_little_endian(format, sound.channels.speakers, 4);
            detail::append_little_endian(format, tag, 4);
            detail::append_little_endian(format, 0, 2);
            detail::append_little_endian(format, 0x10, 2);
            format.append_range(std::as_bytes(std::span{guid_tail}));
        } else if (kind->floating) {
            detail::append_little_endian(format, 0, 2);
        }

        auto header = std::vector<std::byte>{};
        append(header, "RIFF");
        detail::append_little_endian(header, unknown_size, 4);
        append(header, "WAVE");
        append(header, "JUNK");
        detail::append_little_endian(header, ds64_length, 4);
        header.resize(header.size() + ds64_length);
        append(header, "fmt ");
        detail::append_little_endian(header, format.size(), 4);
        header.append_range(format);
        auto fact = std::optional<std::uint64_t>{};
        if (kind->floating) {
            append(header, "fact");
            detail::append_little_endian(header, 4, 4);
            fact = header.size();
            detail::append_little_endian(header, unknown_size, 4);
        }
        append(header, "data");
        detail::append_little_endian(header, unknown_size, 4);
        if (auto written = sink.write(0, header); !written) {
            return std::unexpected(std::move(written).error());
        }

        return wav::writer{std::move(sink), block, header.size(), fact};
    }
} // namespace rei::media
