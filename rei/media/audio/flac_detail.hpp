#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/audio/detail.hpp"

namespace rei::media::detail {
    inline constexpr auto flac_rates = std::to_array<std::uint32_t>({
        0,
        88'200,
        176'400,
        192'000,
        8'000,
        16'000,
        22'050,
        24'000,
        32'000,
        44'100,
        48'000,
        96'000,
    });

    inline constexpr auto flac_depths = std::to_array<std::uint8_t>({0, 8, 12, 0, 16, 20, 24, 32});

    struct flac_header {
        bool variable{};
        std::uint32_t block{};
        std::optional<std::uint32_t> rate{};
        std::uint8_t assignment{};
        std::uint32_t channels{};
        std::optional<std::uint8_t> depth{};
        std::uint64_t number{};
        std::size_t number_start{};
        std::size_t number_end{};
        std::size_t length{};
    };

    struct flac_frame {
        std::uint32_t block;
        std::uint32_t rate;
        std::uint32_t channels;
        std::uint8_t depth;
    };

    class md5 {
      private:
        std::array<std::uint32_t, 4> m_state{0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
        std::array<std::byte, 64> m_pending{};
        std::size_t m_held{};
        std::uint64_t m_length{};

        auto _block(std::span<const std::byte, 64> block) noexcept -> void;

      public:
        auto update(std::span<const std::byte> bytes) noexcept -> void;
        [[nodiscard]] auto finish() noexcept -> std::array<std::byte, 16>;
    };

    [[nodiscard]] auto read_flac_header(std::span<const std::byte> bytes) noexcept
        -> std::expected<detail::flac_header, std::string_view>;
    [[nodiscard]] auto flac_crc8(std::span<const std::byte> bytes) noexcept -> std::uint8_t;
    [[nodiscard]] auto flac_crc16(std::span<const std::byte> bytes, std::uint16_t crc = 0) noexcept
        -> std::uint16_t;
    auto write_flac_number(std::uint64_t number, std::vector<std::byte>& into) -> void;

    [[nodiscard]] auto decode_flac_frame(std::span<const std::byte> data, const detail::flac_info& info,
                                         std::vector<std::int64_t>& samples)
        -> std::expected<detail::flac_frame, rei::error>;

    auto hash_flac_samples(detail::md5& hash, std::span<const std::int64_t> samples, std::uint32_t block,
                           std::uint32_t channels, std::uint8_t depth, std::vector<std::byte>& scratch)
        -> void;
} // namespace rei::media::detail
