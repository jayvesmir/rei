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
#include "rei/media/audio/flac.hpp"
#include "rei/media/audio/flac_detail.hpp"
#include "rei/media/error_code.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    namespace {
        constexpr auto fixed_coefficients = std::to_array<std::array<std::int64_t, 4>>({
            {0, 0, 0, 0},
            {1, 0, 0, 0},
            {2, -1, 0, 0},
            {3, -3, 1, 0},
            {4, -6, 4, -1},
        });

        constexpr auto crc8_table = [] -> std::array<std::uint8_t, 256> {
            auto table = std::array<std::uint8_t, 256>{};
            for (auto i = 0uz; i < table.size(); i++) {
                auto value = static_cast<std::uint32_t>(i);
                for (auto bit = 0; bit < 8; bit++) {
                    value = (value & 0x80) != 0 ? (value << 1) ^ 0x07 : value << 1;
                }

                table[i] = static_cast<std::uint8_t>(value);
            }

            return table;
        }();

        constexpr auto crc16_tables = [] -> std::array<std::array<std::uint16_t, 256>, 8> {
            auto tables = std::array<std::array<std::uint16_t, 256>, 8>{};
            for (auto i = 0uz; i < 256; i++) {
                auto value = static_cast<std::uint32_t>(i) << 8;
                for (auto bit = 0; bit < 8; bit++) {
                    value = (value & 0x8000) != 0 ? (value << 1) ^ 0x8005 : value << 1;
                }

                tables[0][i] = static_cast<std::uint16_t>(value);
            }
            for (auto i = 0uz; i < 256; i++) {
                for (auto table = 1uz; table < tables.size(); table++) {
                    const auto previous = tables[table - 1][i];
                    tables[table][i] = static_cast<std::uint16_t>((previous << 8) ^ tables[0][previous >> 8]);
                }
            }

            return tables;
        }();

        using failure = std::unexpected<std::string_view>;

        auto read_sample(detail::fast_bit_reader& bits, std::uint32_t width) noexcept -> std::int64_t {
            if (width <= 32) {
                return bits.signed_bits(width);
            }

            const auto high = std::int64_t{bits.signed_bits(width - 32)};
            return (high * (std::int64_t{1} << 32)) + bits.bits(32);
        }

        auto read_residual(detail::fast_bit_reader& bits, std::span<std::int64_t> samples,
                           std::uint32_t order) -> std::expected<void, std::string_view> {
            const auto method = bits.bits(2);
            if (method > 1) {
                return failure{"uses a reserved residual coding method"};
            }

            const auto parameter_bits = method == 0 ? 4U : 5U;
            const auto escape = (1U << parameter_bits) - 1;
            const auto partition_order = bits.bits(4);
            const auto block = samples.size();
            const auto partitions = std::size_t{1} << partition_order;
            const auto per_partition = block >> partition_order;
            if (block % partitions != 0 || per_partition < order) {
                return failure{"has a partition order that doesn't divide its block"};
            }

            auto index = std::size_t{order};
            for (auto partition = 0uz; partition < partitions; partition++) {
                const auto end = (partition + 1) * per_partition;
                const auto parameter = bits.bits(parameter_bits);
                if (parameter == escape) {
                    const auto width = bits.bits(5);
                    for (; index < end; index++) {
                        samples[index] = bits.signed_bits(width);
                    }
                } else {
                    for (; index < end; index++) {
                        const auto folded = bits.rice(parameter);
                        samples[index] =
                            static_cast<std::int64_t>((folded >> 1) ^ (std::uint64_t{} - (folded & 1)));
                    }
                }
                if (bits.overran()) {
                    return failure{"ends inside its residual"};
                }
            }

            return {};
        }

        using coefficients = std::array<std::int64_t, 32>;

        template <std::size_t order>
        auto predict(std::span<std::int64_t> samples, const coefficients& weights, std::uint32_t shift,
                     std::uint32_t width) -> std::expected<void, std::string_view> {
            const auto lowest = -(std::int64_t{1} << (width - 1));
            const auto highest = (std::int64_t{1} << (width - 1)) - 1;
            for (auto i = order; i < samples.size(); i++) {
                const auto sum = [&]<std::size_t... taps>(std::index_sequence<taps...>) -> std::int64_t {
                    return ((weights[taps] * samples[i - 1 - taps]) + ... + std::int64_t{});
                }(std::make_index_sequence<order>{});
                const auto value = static_cast<std::int64_t>(static_cast<std::uint64_t>(sum >> shift) +
                                                             static_cast<std::uint64_t>(samples[i]));
                if (value < lowest || value > highest) {
                    return failure{"predicts a sample beyond its bit depth"};
                }

                samples[i] = value;
            }

            return {};
        }

        constexpr auto predictors = []<std::size_t... orders>(std::index_sequence<orders...>) -> auto {
            return std::array{&predict<orders>...};
        }(std::make_index_sequence<33>{});

        auto read_subframe(detail::fast_bit_reader& bits, std::span<std::int64_t> samples,
                           std::uint32_t width) -> std::expected<void, std::string_view> {
            if (bits.flag()) {
                return failure{"has a header that doesn't start with a zero bit"};
            }

            const auto type = bits.bits(6);
            const auto wasted = bits.flag() ? bits.zeros() + 1 : 0U;
            if (wasted >= width) {
                return failure{"has as many wasted bits as its bit depth"};
            }

            const auto used = width - wasted;
            const auto block = samples.size();
            if (type == 0) {
                const auto value = read_sample(bits, used);
                std::ranges::fill(samples, value);
            } else if (type == 1) {
                for (auto& sample : samples) {
                    sample = read_sample(bits, used);
                }
            } else if ((type >= 8 && type <= 12) || type >= 32) {
                const auto order = type >= 32 ? type - 31 : type - 8;
                if (order > block) {
                    return failure{"has a predictor longer than its block"};
                }

                for (auto i = 0uz; i < order; i++) {
                    samples[i] = read_sample(bits, used);
                }

                auto weights = coefficients{};
                auto shift = 0U;
                if (type >= 32) {
                    const auto precision = bits.bits(4) + 1;
                    const auto signed_shift = bits.signed_bits(5);
                    if (precision == 16) {
                        return failure{"has the forbidden coefficient precision 0b1111"};
                    }
                    if (signed_shift < 0) {
                        return failure{"has a negative prediction shift"};
                    }

                    shift = static_cast<std::uint32_t>(signed_shift);
                    for (auto i = 0uz; i < order; i++) {
                        weights[i] = bits.signed_bits(precision);
                    }
                } else {
                    std::ranges::copy(fixed_coefficients[order], weights.begin());
                }

                if (auto residual = read_residual(bits, samples, order); !residual) {
                    return residual;
                }
                if (auto predicted = predictors[order](samples, weights, shift, used); !predicted) {
                    return predicted;
                }
            } else {
                return failure{"has a reserved subframe type"};
            }

            if (bits.overran()) {
                return failure{"ends past its frame"};
            }
            if (wasted > 0) {
                for (auto& sample : samples) {
                    sample = static_cast<std::int64_t>(static_cast<std::uint64_t>(sample) << wasted);
                }
            }

            return {};
        }
    } // namespace

    auto detail::flac_crc8(std::span<const std::byte> bytes) noexcept -> std::uint8_t {
        auto crc = std::uint8_t{};
        for (const auto byte : bytes) {
            crc = crc8_table[crc ^ std::to_integer<std::uint8_t>(byte)];
        }

        return crc;
    }

    auto detail::flac_crc16(std::span<const std::byte> bytes, std::uint16_t crc) noexcept -> std::uint16_t {
        auto rest = bytes;
        auto value = std::uint32_t{crc};
        while (rest.size() >= 8) {
            const auto byte = [&](std::size_t index) -> std::uint32_t {
                return std::to_integer<std::uint32_t>(rest[index]);
            };
            value = crc16_tables[7][(value >> 8) ^ byte(0)] ^ crc16_tables[6][(value & 0xff) ^ byte(1)] ^
                    crc16_tables[5][byte(2)] ^ crc16_tables[4][byte(3)] ^ crc16_tables[3][byte(4)] ^
                    crc16_tables[2][byte(5)] ^ crc16_tables[1][byte(6)] ^ crc16_tables[0][byte(7)];
            rest = rest.subspan(8);
        }
        for (const auto byte : rest) {
            value = ((value << 8) & 0xffff) ^
                    crc16_tables[0][(value >> 8) ^ std::to_integer<std::uint32_t>(byte)];
        }

        return static_cast<std::uint16_t>(value);
    }

    auto detail::write_flac_number(std::uint64_t number, std::vector<std::byte>& into) -> void {
        if (number < 0x80) {
            into.push_back(static_cast<std::byte>(number));
            return;
        }

        auto count = 2U;
        while (count < 7 && number >= (std::uint64_t{1} << ((5 * count) + 1))) {
            count++;
        }

        const auto lead = static_cast<std::uint32_t>(0xff00 >> count) & 0xff;
        into.push_back(static_cast<std::byte>(lead | (number >> (6 * (count - 1)))));
        for (auto i = count - 1; i > 0; i--) {
            into.push_back(static_cast<std::byte>(0x80 | ((number >> (6 * (i - 1))) & 0x3f)));
        }
    }

    auto detail::read_flac_header(std::span<const std::byte> bytes) noexcept
        -> std::expected<detail::flac_header, std::string_view> {
        const auto byte = [&](std::size_t index) -> std::uint32_t {
            return std::to_integer<std::uint32_t>(bytes[index]);
        };
        if (bytes.size() < 6) {
            return failure{"is shorter than a frame header"};
        }
        if (byte(0) != 0xff || (byte(1) & 0xfe) != 0xf8) {
            return failure{"doesn't start with a frame sync code"};
        }

        auto header = detail::flac_header{.variable = (byte(1) & 1) != 0};
        const auto block_code = byte(2) >> 4;
        const auto rate_code = byte(2) & 0xf;
        const auto channel_code = byte(3) >> 4;
        const auto depth_code = (byte(3) >> 1) & 7;
        if (block_code == 0) {
            return failure{"has a reserved block size"};
        }
        if (rate_code == 15) {
            return failure{"has the forbidden sample rate 0b1111"};
        }
        if (channel_code > 10) {
            return failure{"has a reserved channel assignment"};
        }
        if (depth_code == 3 || (byte(3) & 1) != 0) {
            return failure{"has a reserved bit depth or reserved bit"};
        }

        header.assignment = static_cast<std::uint8_t>(channel_code);
        header.channels = channel_code < 8 ? channel_code + 1 : 2;
        if (depth_code != 0) {
            header.depth = detail::flac_depths[depth_code];
        }

        const auto lead = byte(4);
        const auto count = static_cast<std::size_t>(std::countl_one(static_cast<std::uint8_t>(lead)));
        if (count == 1 || count == 8 || (count == 7 && !header.variable)) {
            return failure{"has a damaged frame or sample number"};
        }

        const auto length = std::max(count, 1uz);
        if (bytes.size() < 4 + length + 1) {
            return failure{"is shorter than a frame header"};
        }

        header.number = count == 0 ? lead : lead & (0x7fU >> count);
        for (auto i = 1uz; i < length; i++) {
            if ((byte(4 + i) & 0xc0) != 0x80) {
                return failure{"has a damaged frame or sample number"};
            }

            header.number = (header.number << 6) | (byte(4 + i) & 0x3f);
        }

        header.number_start = 4;
        header.number_end = 4 + length;
        auto offset = header.number_end;
        constexpr auto block_bytes = std::array{0uz, 0uz, 0uz, 0uz, 0uz, 0uz, 1uz, 2uz};
        constexpr auto rate_bytes = std::array{0uz, 0uz, 0uz, 0uz, 1uz, 2uz, 2uz};
        const auto extra = (block_code < 8 ? block_bytes[block_code] : 0uz) +
                           (rate_code >= 8 ? rate_bytes[rate_code - 8] : 0uz);
        if (bytes.size() < offset + extra + 1) {
            return failure{"is shorter than a frame header"};
        }

        const auto take = [&](std::size_t width) -> std::uint32_t {
            auto value = std::uint32_t{};
            for (auto i = 0uz; i < width; i++) {
                value = (value << 8) | byte(offset);
                offset++;
            }

            return value;
        };
        if (block_code == 1) {
            header.block = 192;
        } else if (block_code <= 5) {
            header.block = 576U << (block_code - 2);
        } else if (block_code <= 7) {
            header.block = take(block_code == 6 ? 1 : 2) + 1;
            if (header.block > 0xffff) {
                return failure{"has the forbidden block size 65536"};
            }
        } else {
            header.block = 1U << block_code;
        }

        if (rate_code == 12) {
            header.rate = take(1) * 1'000;
        } else if (rate_code == 13) {
            header.rate = take(2);
        } else if (rate_code == 14) {
            header.rate = take(2) * 10;
        } else if (rate_code != 0) {
            header.rate = detail::flac_rates[rate_code];
        }

        if (detail::flac_crc8(bytes.first(offset)) != byte(offset)) {
            return failure{"has a header whose CRC-8 doesn't hold"};
        }

        header.length = offset + 1;
        return header;
    }

    auto detail::decode_flac_frame(std::span<const std::byte> data, const detail::flac_info& info,
                                   std::vector<std::int64_t>& samples)
        -> std::expected<detail::flac_frame, rei::error> {
        const auto header = detail::read_flac_header(data);
        if (!header) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the FLAC frame {}", header.error()),
            });
        }
        if (data.size() < header->length + 2) {
            return std::unexpected(rei::error{
                media::error_code::truncated,
                std::format("the FLAC frame of {} bytes ends inside its header", data.size()),
            });
        }
        if (detail::flac_crc16(data) != 0) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the CRC-16 of the FLAC frame of {} bytes doesn't hold", data.size()),
            });
        }

        const auto frame = detail::flac_frame{
            .block = header->block,
            .rate = header->rate.value_or(info.rate),
            .channels = header->channels,
            .depth = header->depth.value_or(info.depth),
        };
        samples.resize(std::size_t{frame.block} * frame.channels);

        const auto body = data.subspan(header->length, data.size() - header->length - 2);
        auto bits = detail::fast_bit_reader{body};
        for (auto channel = 0U; channel < frame.channels; channel++) {
            const auto side = (header->assignment == 8 && channel == 1) ||
                              (header->assignment == 9 && channel == 0) ||
                              (header->assignment == 10 && channel == 1);
            const auto into = std::span{samples}.subspan(std::size_t{channel} * frame.block, frame.block);
            if (auto read = read_subframe(bits, into, frame.depth + (side ? 1U : 0U)); !read) {
                return std::unexpected(rei::error{
                    media::error_code::invalid_data,
                    std::format("subframe {} of the FLAC frame {}", channel, read.error()),
                });
            }
        }

        bits.align();
        if (bits.position() != body.size() * 8) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the subframes of the FLAC frame end at byte {} of {}",
                            header->length + (bits.position() / 8), data.size() - 2),
            });
        }

        if (header->assignment >= 8) {
            const auto first = std::span{samples}.first(frame.block);
            const auto second = std::span{samples}.subspan(frame.block, frame.block);
            for (auto i = 0uz; i < frame.block; i++) {
                const auto left = first[i];
                const auto right = second[i];
                if (header->assignment == 8) {
                    second[i] = left - right;
                } else if (header->assignment == 9) {
                    first[i] = left + right;
                } else {
                    const auto mid = (left * 2) | (right & 1);
                    first[i] = (mid + right) >> 1;
                    second[i] = (mid - right) >> 1;
                }
            }
        }

        return frame;
    }

    flac::decoder::decoder(std::uint32_t rate, std::uint32_t channels, std::uint8_t depth) noexcept
        : m_rate(rate), m_channels(channels), m_depth(depth) {}

    auto flac::decoder::make(const media::audio_stream& stream) -> std::expected<decoder, rei::error> {
        if (!flac::matches(stream)) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the FLAC decoder can't decode {}", stream.codec),
            });
        }

        const auto info = detail::read_flac_info(stream.config);
        if (!info) {
            return std::unexpected(info.error());
        }
        if (info->depth < 4) {
            return std::unexpected(rei::error{
                media::error_code::invalid_data,
                std::format("the STREAMINFO record has {} bits per sample, FLAC has 4 to 32", info->depth),
            });
        }
        if (info->channels != stream.sound.channels.count || info->rate != stream.sound.rate) {
            return std::unexpected(rei::error{
                media::error_code::invalid_argument,
                std::format("the STREAMINFO record has {} channels at {} Hz, the stream {} at {} Hz",
                            info->channels, info->rate, stream.sound.channels.count, stream.sound.rate),
            });
        }

        return decoder{info->rate, info->channels, info->depth};
    }

    auto flac::decoder::decode(std::span<const std::byte> data, std::vector<float>& into)
        -> std::expected<void, rei::error> {
        into.clear();
        const auto info = detail::flac_info{
            .rate = m_rate,
            .channels = static_cast<std::uint8_t>(m_channels),
            .depth = m_depth,
        };
        const auto frame = detail::decode_flac_frame(data, info, m_samples);
        if (!frame) {
            return std::unexpected(frame.error());
        }
        if (frame->channels != m_channels || frame->rate != m_rate) {
            return std::unexpected(rei::error{
                media::error_code::not_supported,
                std::format("a FLAC frame has {} channels at {} Hz in a stream of {} at {} Hz",
                            frame->channels, frame->rate, m_channels, m_rate),
            });
        }

        const auto scale = 1.0F / static_cast<float>(std::uint64_t{1} << (frame->depth - 1));
        into.resize(m_samples.size());
        for (auto channel = 0uz; channel < m_channels; channel++) {
            const auto from = std::span{m_samples}.subspan(channel * frame->block, frame->block);
            for (auto i = 0uz; i < frame->block; i++) {
                into[(i * m_channels) + channel] = static_cast<float>(from[i]) * scale;
            }
        }

        return {};
    }

    auto flac::matches(const media::audio_stream& stream) noexcept -> bool {
        return stream.codec == "flac";
    }
} // namespace rei::media
