#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/video/core.hpp"

namespace rei::media::detail {
    inline constexpr auto chromaticity_steps = 50000.0;
    inline constexpr auto luminance_steps = 10000.0;

    template <typename ValueType>
    [[nodiscard]] auto big_endian(std::span<const std::byte> bytes, std::size_t offset) noexcept
        -> ValueType {
        auto value = ValueType{};
        for (const auto byte : bytes.subspan(offset, sizeof(ValueType))) {
            value = static_cast<ValueType>((value << 8) | std::to_integer<ValueType>(byte));
        }

        return value;
    }

    auto append_big_endian(std::vector<std::byte>& into, std::uint64_t value, std::size_t width) -> void;

    class bit_reader {
      private:
        std::span<const std::byte> m_bytes;
        std::size_t m_position{};

      public:
        explicit bit_reader(std::span<const std::byte> bytes) noexcept : m_bytes(bytes) {}

        [[nodiscard]] auto position() const noexcept -> std::size_t { return m_position; }
        [[nodiscard]] auto overran() const noexcept -> bool { return m_position > m_bytes.size() * 8; }

        auto bits(std::uint32_t count) noexcept -> std::uint32_t {
            auto value = std::uint32_t{};
            for (auto i = std::uint32_t{}; i < count; i++) {
                const auto byte = m_position / 8;
                const auto bit =
                    byte < m_bytes.size()
                        ? (std::to_integer<std::uint32_t>(m_bytes[byte]) >> (7 - (m_position % 8))) & 1
                        : 0;
                value = (value << 1) | bit;
                m_position++;
            }

            return value;
        }

        auto flag() noexcept -> bool { return bits(1) != 0; }

        auto signed_bits(std::uint32_t count) noexcept -> std::int32_t {
            const auto value = static_cast<std::int32_t>(bits(count));
            const auto sign = std::int32_t{1} << (count - 1);
            return (value & sign) != 0 ? value - (2 * sign) : value;
        }

        auto golomb() noexcept -> std::uint32_t {
            auto zeros = 0uz;
            while (!flag() && !overran()) {
                zeros++;
            }
            if (zeros >= 32) {
                return std::numeric_limits<std::uint32_t>::max();
            }

            const auto width = static_cast<std::uint32_t>(zeros);
            return bits(width) + ((std::uint32_t{1} << width) - 1);
        }

        auto signed_golomb() noexcept -> std::int64_t {
            const auto code = std::int64_t{golomb()};
            return (code % 2) != 0 ? (code + 1) / 2 : -(code / 2);
        }

        auto non_symmetric(std::uint32_t count) noexcept -> std::uint32_t {
            if (count == 0) {
                return 0;
            }

            const auto width = static_cast<std::uint32_t>(std::bit_width(count));
            const auto threshold = (std::uint32_t{1} << width) - count;
            const auto value = bits(width - 1);
            if (value < threshold) {
                return value;
            }

            return (value << 1) - threshold + bits(1);
        }

        auto zero_padding() noexcept -> bool {
            auto clear = true;
            while (m_position % 8 != 0) {
                clear = !flag() && clear;
            }

            return clear;
        }

        auto trailing(std::size_t end) noexcept -> bool {
            if (m_position >= end || !flag()) {
                return false;
            }

            auto clear = true;
            while (m_position < end) {
                clear = !flag() && clear;
            }

            return clear;
        }

        [[nodiscard]] auto more_data() const noexcept -> bool {
            for (auto byte = m_bytes.size(); byte > 0; byte--) {
                const auto value = std::to_integer<std::uint32_t>(m_bytes[byte - 1]);
                if (value != 0) {
                    const auto stop =
                        ((byte - 1) * 8) + 7 - static_cast<std::size_t>(std::countr_zero(value));
                    return m_position < stop;
                }
            }

            return false;
        }
    };

    class syntax_reader {
      private:
        detail::bit_reader m_bits;
        std::string m_where;
        std::optional<rei::error> m_error;

      public:
        syntax_reader(std::span<const std::byte> bytes, std::string where) noexcept;

        [[nodiscard]] auto where() const noexcept -> const std::string& { return m_where; }
        [[nodiscard]] auto position() const noexcept -> std::size_t { return m_bits.position(); }
        [[nodiscard]] auto more_data() const noexcept -> bool { return m_bits.more_data(); }

        auto bits(std::uint32_t count) noexcept -> std::uint32_t { return m_bits.bits(count); }
        auto flag() noexcept -> bool { return m_bits.flag(); }
        auto bits(std::string_view name, std::uint32_t count, std::uint32_t low, std::uint32_t high)
            -> std::uint32_t;
        auto golomb(std::string_view name, std::uint32_t high) -> std::uint32_t;
        auto signed_golomb(std::string_view name, std::int32_t low, std::int32_t high) -> std::int32_t;
        auto fail(rei::error error) -> void;
        auto finish() -> std::expected<void, rei::error>;
        auto finish_trailing() -> std::expected<void, rei::error>;
    };

    struct nal_unit {
        std::size_t offset;
        std::span<const std::byte> bytes;
    };

    struct avc_record {
        std::uint32_t profile;
        std::uint32_t length_size;
        std::vector<std::span<const std::byte>> sequences;
        std::vector<std::span<const std::byte>> pictures;
        std::span<const std::byte> rest;
    };

    [[nodiscard]] auto printable(std::span<const std::byte> bytes) -> std::string;
    [[nodiscard]] auto with_colour(const media::frame_info& frames, std::array<std::uint64_t, 3> points,
                                   bool full) noexcept -> std::optional<media::frame_info>;
    [[nodiscard]] auto coded_colour(const media::frame_info& container, std::array<std::uint32_t, 3> points,
                                    bool full, media::chroma_siting siting) noexcept -> media::frame_info;
    [[nodiscard]] auto read_avc_record(std::span<const std::byte> record)
        -> std::expected<avc_record, rei::error>;
    [[nodiscard]] auto frame_format_of(std::string_view codec, std::span<const std::byte> record)
        -> std::expected<media::frame_format, rei::error>;
    [[nodiscard]] auto nal_units(std::span<const std::byte> data, std::uint32_t length_size)
        -> std::expected<std::vector<detail::nal_unit>, rei::error>;
    [[nodiscard]] auto annex_b_units(std::span<const std::byte> data)
        -> std::expected<std::vector<detail::nal_unit>, rei::error>;
    [[nodiscard]] auto unescaped(std::span<const std::byte> bytes, std::size_t limit)
        -> std::vector<std::byte>;
    [[nodiscard]] auto check_records(media::transfer transfer,
                                     const std::optional<media::mastering_display>& mastering,
                                     const std::optional<media::content_light_level>& light_level)
        -> std::expected<void, rei::error>;
    [[nodiscard]] auto mastering_payload(const media::mastering_display& mastering)
        -> std::expected<std::vector<std::byte>, rei::error>;
    [[nodiscard]] auto mdat_front(std::optional<std::uint64_t> payload) -> std::vector<std::byte>;
    [[nodiscard]] auto mdat_header(std::uint64_t payload) -> std::vector<std::byte>;
    [[nodiscard]] auto chunk_offsets(std::span<const std::uint64_t> offsets) -> std::vector<std::byte>;
} // namespace rei::media::detail
