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
#include "rei/media/audio/bits.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media::detail {
    struct pcm_kind {
        std::string_view codec;
        std::uint8_t bytes;
        bool floating;
        bool big;
        bool sign;
    };

    inline constexpr auto pcm_kinds = std::to_array<detail::pcm_kind>({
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

    struct wave_format {
        std::uint32_t tag;
        media::sound_info sound;
        std::optional<std::string_view> codec;
        std::optional<std::uint8_t> depth;
        std::uint64_t block;
        std::span<const std::byte> extension;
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

    struct aac_config {
        std::uint8_t object_type{2};
        std::uint32_t rate{};
        std::uint8_t channels{};
        std::optional<std::uint32_t> length{};
        std::optional<std::uint32_t> extended_rate{};
        std::size_t position{};
    };

    struct opus_head {
        std::uint8_t channels{2};
        std::uint16_t pre_skip{};
        std::uint32_t input_rate{48'000};
        std::int16_t gain{};
        std::uint8_t family{};
        std::uint8_t streams{1};
        std::uint8_t coupled{1};
        std::array<std::uint8_t, 255> mapping{0, 1};
    };

    struct flac_info {
        std::uint16_t smallest_block{};
        std::uint16_t largest_block{};
        std::uint32_t smallest_frame{};
        std::uint32_t largest_frame{};
        std::uint32_t rate{};
        std::uint8_t channels{};
        std::uint8_t depth{};
        std::uint64_t samples{};
        std::array<std::byte, 16> md5{};
    };

    struct mp3_header {
        std::uint8_t version{1};
        std::uint8_t layer{3};
        bool checksum{};
        std::uint8_t bitrate_index{};
        std::uint8_t rate_index{};
        std::uint32_t bitrate{};
        std::uint32_t rate{};
        bool padding{};
        bool private_bit{};
        std::uint8_t mode{};
        std::uint8_t mode_extension{};
        bool copyright{};
        bool original{};
        std::uint8_t emphasis{};
        std::uint8_t channels{};
        std::uint32_t samples{};
        std::uint32_t size{};
    };

    enum class aac_element : std::uint8_t { single, pair, coupling, effects, data, program, fill, end };

    struct aac_channel_element {
        detail::aac_element kind;
        std::uint8_t tag;
        std::array<std::uint32_t, 2> speakers;
    };

    [[nodiscard]] auto pcm_kind_of(std::string_view codec) noexcept -> std::optional<detail::pcm_kind>;
    [[nodiscard]] auto pcm_codec(std::uint32_t bits, bool floating, bool big, bool sign) noexcept
        -> std::optional<std::string_view>;
    [[nodiscard]] auto read_wave_format(std::span<const std::byte> body, bool big, std::string_view where)
        -> std::expected<detail::wave_format, rei::error>;
    [[nodiscard]] auto write_wave_format(const detail::pcm_kind& kind, const media::sound_info& sound,
                                         std::uint64_t valid_bits) -> std::vector<std::byte>;

    [[nodiscard]] auto read_aac_config(std::span<const std::byte> config)
        -> std::expected<detail::aac_config, rei::error>;
    [[nodiscard]] auto write_aac_config(const media::sound_info& info)
        -> std::expected<std::vector<std::byte>, rei::error>;
    [[nodiscard]] auto read_aac_program(detail::fast_bit_reader& bits)
        -> std::expected<std::vector<detail::aac_channel_element>, rei::error>;
    [[nodiscard]] auto aac_program_layout(std::span<const std::byte> config)
        -> std::optional<media::channel_layout>;

    [[nodiscard]] auto read_opus_head(std::span<const std::byte> config)
        -> std::expected<detail::opus_head, rei::error>;
    [[nodiscard]] auto opus_layout(const detail::opus_head& head) noexcept -> media::channel_layout;
    [[nodiscard]] auto write_opus_head(const detail::opus_head& head) -> std::vector<std::byte>;

    [[nodiscard]] auto read_flac_info(std::span<const std::byte> config)
        -> std::expected<detail::flac_info, rei::error>;
    [[nodiscard]] auto write_flac_info(const detail::flac_info& info) -> std::vector<std::byte>;

    [[nodiscard]] auto read_mp3_header(std::span<const std::byte> bytes) noexcept
        -> std::optional<detail::mp3_header>;
    [[nodiscard]] auto mp3_bitrates(std::uint8_t version, std::uint8_t layer) noexcept
        -> std::span<const std::uint16_t, 15>;

    [[nodiscard]] auto named_layout(std::uint32_t channels) noexcept -> media::channel_layout;
    [[nodiscard]] auto alac_layout(std::uint32_t channels) noexcept -> media::channel_layout;
    [[nodiscard]] auto aac_layout(std::uint32_t configuration) noexcept
        -> std::optional<media::channel_layout>;

    [[nodiscard]] auto packet_length(const media::audio_stream& stream,
                                     std::span<const std::byte> data) noexcept -> std::optional<media::ticks>;
    [[nodiscard]] auto preroll_of(const media::audio_stream& stream) noexcept -> media::ticks;
} // namespace rei::media::detail
