#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace rei::media::detail {
    class fast_bit_reader {
      private:
        std::span<const std::byte> m_bytes;
        std::size_t m_next{};
        std::uint64_t m_cache{};
        std::uint32_t m_cached{};
        std::size_t m_missing{};

        auto _fill() noexcept -> void {
            auto word = std::uint64_t{};
            if (m_bytes.size() - m_next >= sizeof(word)) {
                std::memcpy(&word, m_bytes.data() + m_next, sizeof(word));
                if constexpr (std::endian::native == std::endian::little) {
                    word = std::byteswap(word);
                }

                m_cache |= word >> m_cached;
                m_next += (63 - m_cached) / 8;
                m_cached |= 56;
                return;
            }

            while (m_cached <= 56) {
                if (m_next < m_bytes.size()) {
                    m_cache |= std::to_integer<std::uint64_t>(m_bytes[m_next]) << (56 - m_cached);
                    m_next++;
                } else {
                    m_missing += 8;
                }

                m_cached += 8;
            }
        }

      public:
        explicit fast_bit_reader(std::span<const std::byte> bytes) noexcept : m_bytes(bytes) { _fill(); }

        [[nodiscard]] auto position() const noexcept -> std::size_t {
            return (m_next * 8) + m_missing - m_cached;
        }
        [[nodiscard]] auto overran() const noexcept -> bool { return position() > m_bytes.size() * 8; }

        [[nodiscard]] auto peek(std::uint32_t count) const noexcept -> std::uint32_t {
            return count == 0 ? 0 : static_cast<std::uint32_t>(m_cache >> (64 - count));
        }

        auto skip(std::uint32_t count) noexcept -> void {
            m_cache <<= count;
            m_cached -= count;
            _fill();
        }

        auto skip_far(std::size_t count) noexcept -> void {
            for (; count > 32; count -= 32) {
                skip(32);
            }

            skip(static_cast<std::uint32_t>(count));
        }

        auto bits(std::uint32_t count) noexcept -> std::uint32_t {
            const auto value = peek(count);
            skip(count);
            return value;
        }

        auto flag() noexcept -> bool { return bits(1) != 0; }

        auto signed_bits(std::uint32_t count) noexcept -> std::int32_t {
            if (count == 0) {
                return 0;
            }

            return static_cast<std::int32_t>(bits(count) << (32 - count)) >> (32 - count);
        }

        auto zeros() noexcept -> std::uint32_t {
            auto count = std::uint32_t{};
            while (true) {
                const auto leading = static_cast<std::uint32_t>(std::countl_zero(peek(32)));
                if (leading < 32) {
                    skip(leading + 1);
                    return count + leading;
                }
                if (overran()) {
                    return count;
                }

                skip(32);
                count += 32;
            }
        }

        auto rice(std::uint32_t parameter) noexcept -> std::uint64_t {
            const auto leading = static_cast<std::uint32_t>(std::countl_zero(m_cache));
            const auto length = leading + 1 + parameter;
            if (length > 32) {
                const auto high = std::uint64_t{zeros()};
                return (high << parameter) | bits(parameter);
            }

            const auto low = bits(length) & ((std::uint64_t{1} << parameter) - 1);
            return (std::uint64_t{leading} << parameter) | low;
        }

        auto align() noexcept -> void { skip(static_cast<std::uint32_t>((8 - (position() % 8)) % 8)); }
    };

    class bit_writer {
      private:
        std::vector<std::byte>& m_into;
        std::uint64_t m_cache{};
        std::uint32_t m_cached{};
        std::size_t m_start;

      public:
        explicit bit_writer(std::vector<std::byte>& into) noexcept : m_into(into), m_start(into.size()) {}

        [[nodiscard]] auto position() const noexcept -> std::size_t {
            return ((m_into.size() - m_start) * 8) + m_cached;
        }

        auto bits(std::uint32_t value, std::uint32_t count) -> void {
            const auto mask = (std::uint64_t{1} << count) - 1;
            m_cache = (m_cache << count) | (value & mask);
            m_cached += count;
            while (m_cached >= 8) {
                m_cached -= 8;
                m_into.push_back(static_cast<std::byte>((m_cache >> m_cached) & 0xff));
            }
        }

        auto zeros(std::uint32_t count) -> void {
            while (count > 0) {
                const auto step = std::min(count, std::uint32_t{32});
                bits(0, step);
                count -= step;
            }
        }

        auto align() -> void { bits(0, (8 - m_cached) % 8); }
    };
} // namespace rei::media::detail
