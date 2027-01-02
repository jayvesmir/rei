#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/crypto/error_code.hpp"

namespace rei::crypto {
    template <crypto::compression_format Format>
    compressor<Format>::compressor(std::unique_ptr<compressor::state> state) noexcept
        : m_state(std::move(state)) {}

    template <crypto::compression_format Format>
    compressor<Format>::compressor(compressor&& other) noexcept = default;

    template <crypto::compression_format Format>
    auto compressor<Format>::operator=(compressor&& other) noexcept -> compressor& = default;

    template <crypto::compression_format Format> compressor<Format>::~compressor() = default;

    template <crypto::compression_format Format>
    auto compressor<Format>::make(const crypto::compress_options& options)
        -> std::expected<compressor, rei::error> {
        return compressor::state::make(options).transform(
            [](std::unique_ptr<compressor::state> made) -> compressor {
                return compressor{std::move(made)};
            });
    }

    template <crypto::compression_format Format>
    auto compressor<Format>::compress_chunk(std::span<const std::byte> data, crypto::chunk_mode mode,
                                            std::vector<std::byte>& out) -> std::expected<void, rei::error> {
        return m_state->compress_chunk(data, mode, out);
    }

    template <crypto::compression_format Format> auto compressor<Format>::reset() noexcept -> void {
        (*m_state).reset();
    }

    template <crypto::compression_format Format>
    decompressor<Format>::decompressor(std::unique_ptr<decompressor::state> state,
                                       std::optional<std::size_t> max_size) noexcept
        : m_state(std::move(state)), m_max_size(max_size) {}

    template <crypto::compression_format Format>
    decompressor<Format>::decompressor(decompressor&& other) noexcept = default;

    template <crypto::compression_format Format>
    auto decompressor<Format>::operator=(decompressor&& other) noexcept -> decompressor& = default;

    template <crypto::compression_format Format> decompressor<Format>::~decompressor() = default;

    template <crypto::compression_format Format>
    auto decompressor<Format>::make(std::optional<std::size_t> max_size,
                                    std::optional<std::uint8_t> window_bits)
        -> std::expected<decompressor, rei::error> {
        return decompressor::state::make(window_bits)
            .transform([&](std::unique_ptr<decompressor::state> made) -> decompressor {
                return decompressor{std::move(made), max_size};
            });
    }

    template <crypto::compression_format Format>
    auto decompressor<Format>::decompress_chunk(std::span<const std::byte> data, std::vector<std::byte>& out)
        -> std::expected<crypto::stream_state, rei::error> {
        if (m_max_size && m_produced > *m_max_size) {
            return std::unexpected(
                rei::error{error_code::output_too_large, std::format("max_size is {} bytes", *m_max_size)});
        }

        return m_state->decompress_chunk(data, out, m_max_size, m_produced);
    }

    template <crypto::compression_format Format> auto decompressor<Format>::reset() noexcept -> void {
        (*m_state).reset();
        m_produced = 0;
    }

    template <crypto::compression_format Format>
    auto decompressor<Format>::max_size(std::optional<std::size_t> max_size) noexcept -> void {
        m_max_size = max_size;
        m_produced = 0;
    }
} // namespace rei::crypto
