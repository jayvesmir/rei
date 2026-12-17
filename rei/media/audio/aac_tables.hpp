#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rei::media::detail {
    struct aac_code {
        std::uint32_t bits;
        std::uint8_t length;
    };

    struct aac_codebook {
        std::span<const detail::aac_code> codes;
        std::uint32_t dimension;
        std::int32_t largest;
        bool sign;
    };

    struct aac_bands {
        std::vector<std::uint16_t> long_offsets;
        std::vector<std::uint16_t> short_offsets;
        std::uint32_t tns_long;
        std::uint32_t tns_short;
    };

    inline constexpr auto aac_rates = std::to_array<std::uint32_t>({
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

    inline constexpr auto aac_zero_book = std::uint8_t{0};
    inline constexpr auto aac_escape_book = std::uint8_t{11};
    inline constexpr auto aac_reserved_book = std::uint8_t{12};
    inline constexpr auto aac_noise_book = std::uint8_t{13};
    inline constexpr auto aac_opposed_intensity_book = std::uint8_t{14};
    inline constexpr auto aac_intensity_book = std::uint8_t{15};
    inline constexpr auto aac_scalefactor_offset = 100;
    inline constexpr auto aac_noise_offset = 90;
    inline constexpr auto aac_difference_offset = 60;
    inline constexpr auto aac_largest_quantity = 8'191;

    [[nodiscard]] auto aac_scalefactor_codes() noexcept -> std::span<const detail::aac_code>;
    [[nodiscard]] auto aac_codebook_of(std::uint32_t book) noexcept -> const detail::aac_codebook&;
    [[nodiscard]] auto aac_rate_index(std::uint32_t rate) noexcept -> std::size_t;
    [[nodiscard]] auto aac_bands_of(std::uint32_t rate, std::uint32_t length) -> detail::aac_bands;
} // namespace rei::media::detail
