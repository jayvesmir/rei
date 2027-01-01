#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "rei/media/audio/detail.hpp"

namespace rei::media::detail::layer3 {
    inline constexpr auto rates = std::to_array<std::uint32_t>({
        44'100,
        48'000,
        32'000,
        22'050,
        24'000,
        16'000,
        11'025,
        12'000,
        8'000,
    });

    inline constexpr auto granule_lines = 576uz;
    inline constexpr auto subbands = 32uz;
    inline constexpr auto subband_lines = 18uz;
    inline constexpr auto long_band_count = 22uz;
    inline constexpr auto short_band_count = 13uz;
    inline constexpr auto decoder_delay = 529;
    inline constexpr auto kept_slots = 15uz;
    inline constexpr auto padded_slots = 24uz;

    [[nodiscard]] auto frequency_index(const detail::mp3_header& header) noexcept -> std::size_t;
    [[nodiscard]] auto granules(const detail::mp3_header& header) noexcept -> std::uint32_t;
    [[nodiscard]] auto side_size(const detail::mp3_header& header) noexcept -> std::uint32_t;
    [[nodiscard]] auto data_offset(const detail::mp3_header& header) noexcept -> std::uint32_t;

    [[nodiscard]] auto write_header(const detail::mp3_header& header) noexcept -> std::array<std::byte, 4>;
    [[nodiscard]] auto same_stream(const detail::mp3_header& first, const detail::mp3_header& second) noexcept
        -> bool;
    [[nodiscard]] auto checksum(std::span<const std::byte> bytes) noexcept -> std::uint16_t;

    struct granule {
        std::uint32_t part2_3_length{};
        std::uint32_t big_values{};
        std::uint32_t global_gain{};
        std::uint32_t scalefac_compress{};
        bool window_switching{};
        std::uint8_t block_type{};
        bool mixed_block{};
        std::array<std::uint8_t, 3> table_select{};
        std::array<std::uint8_t, 3> subblock_gain{};
        std::uint8_t region0_count{};
        std::uint8_t region1_count{};
        bool preflag{};
        bool scalefac_scale{};
        bool count1_table{};

        [[nodiscard]] auto short_blocks() const noexcept -> bool {
            return window_switching && block_type == 2;
        }
        [[nodiscard]] auto mixed() const noexcept -> bool { return short_blocks() && mixed_block; }
    };

    struct side_info {
        std::uint32_t main_data_begin{};
        std::uint32_t private_bits{};
        std::array<std::array<bool, 4>, 2> scfsi{};
        std::array<std::array<layer3::granule, 2>, 2> granules{};
    };

    [[nodiscard]] auto read_side_info(const detail::mp3_header& header,
                                      std::span<const std::byte> bytes) noexcept
        -> std::optional<layer3::side_info>;
    auto write_side_info(const detail::mp3_header& header, const layer3::side_info& side,
                         std::vector<std::byte>& into) -> void;

    struct regions {
        std::uint32_t first_end;
        std::uint32_t second_end;
    };

    [[nodiscard]] auto regions_of(const detail::mp3_header& header, const layer3::granule& granule) noexcept
        -> layer3::regions;

    struct slen_choice {
        std::array<std::uint8_t, 4> slen{};
        std::uint8_t partition{};
        bool preflag{};
    };

    [[nodiscard]] auto lsf_slen(std::uint32_t scalefac_compress, bool intensity) noexcept
        -> layer3::slen_choice;

    struct huffman_code {
        std::uint32_t code;
        std::uint8_t length;
    };

    struct pair_table {
        std::span<const layer3::huffman_code> codes;
        std::uint32_t size;
        std::uint32_t linbits;
    };

    extern const std::array<layer3::pair_table, 32> pair_tables;
    extern const std::array<std::array<layer3::huffman_code, 16>, 2> quad_tables;
    extern const std::array<std::array<std::uint16_t, long_band_count + 1>, 9> long_bands;
    extern const std::array<std::array<std::uint16_t, short_band_count + 1>, 9> short_bands;
    extern const std::array<std::uint8_t, long_band_count> pretab;
    extern const std::array<std::array<std::uint8_t, 2>, 16> slen;
    extern const std::array<std::array<std::array<std::uint8_t, 4>, 3>, 6> lsf_partitions;

    struct transform_tables {
        std::array<float, 512> synthesis_window;
        std::array<std::array<float, 36>, 4> block_windows;
        std::array<float, 12> short_window;
        std::array<float, 8> alias_cs;
        std::array<float, 8> alias_ca;
    };

    [[nodiscard]] auto transforms() noexcept -> const layer3::transform_tables&;

    struct synthesis_tap {
        std::size_t even_row;
        std::size_t odd_row;
        std::array<float, 8> even_weights;
        std::array<float, 8> odd_weights;
    };

    struct synthesis_tables {
        std::array<float, subbands> secants;
        std::array<layer3::synthesis_tap, subbands> taps;
    };

    using synthesis_history = std::array<std::array<float, kept_slots + padded_slots>, subbands>;
} // namespace rei::media::detail::layer3
