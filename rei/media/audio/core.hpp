#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/media/tracks.hpp"

namespace rei::media {
    struct const_samples {
        media::sound_info info;
        std::span<const float> data;
    };

    struct samples {
        media::sound_info info;
        std::span<float> data;

        operator media::const_samples() const noexcept { return {.info = info, .data = data}; }
    };

    template <typename CodecType>
    concept audio_codec =
        std::default_initializable<CodecType> && std::movable<typename CodecType::decoder> &&
        requires(const CodecType& codec, const media::audio_stream& stream, CodecType::decoder& decoder,
                 std::span<const std::byte> data, std::vector<float>& into) {
            { codec.name() } noexcept -> std::convertible_to<std::string_view>;
            { codec.matches(stream) } noexcept -> std::same_as<bool>;
            {
                CodecType::decoder::make(stream)
            } -> std::same_as<std::expected<typename CodecType::decoder, rei::error>>;
            { decoder.decode(data, into) } -> std::same_as<std::expected<void, rei::error>>;
            { decoder.reset() } noexcept -> std::same_as<void>;
        };

    template <typename CodecType>
    concept encoding_audio_codec =
        media::audio_codec<CodecType> && std::movable<typename CodecType::encoder> &&
        requires(const CodecType& settings, const media::sound_info& info, CodecType::encoder& encoder,
                 std::span<const float> block, std::vector<std::byte>& into) {
            { CodecType::encoder::whole_blocks } -> std::convertible_to<bool>;
            {
                CodecType::encoder::make(info, settings)
            } -> std::same_as<std::expected<typename CodecType::encoder, rei::error>>;
            { std::as_const(encoder).stream() } noexcept -> std::same_as<const media::audio_stream&>;
            { std::as_const(encoder).block() } noexcept -> std::same_as<media::ticks>;
            { encoder.encode(block, into) } -> std::same_as<std::expected<void, rei::error>>;
        };
} // namespace rei::media
