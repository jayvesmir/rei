#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/crypto/error_code.hpp"

namespace rei::crypto {
    enum class compression_format : std::uint8_t {
        deflate,
        zlib,
        gzip,

        zstd,

        brotli,
    };

    struct compress_options {
        std::optional<std::int32_t> level{};
        std::optional<std::uint8_t> window_bits{};
    };

    template <crypto::compression_format Format> class compressor {
      private:
        struct state;

        std::unique_ptr<compressor::state> m_state;

        explicit compressor(std::unique_ptr<compressor::state> state) noexcept;

      public:
        static auto make(const crypto::compress_options& options = {})
            -> std::expected<compressor, rei::error>;
        compressor(compressor&& other) noexcept;
        auto operator=(compressor&& other) noexcept -> compressor&;
        ~compressor();

        auto compress_chunk(std::span<const std::byte> data, bool last, std::vector<std::byte>& out)
            -> std::expected<void, rei::error>;
        auto reset() noexcept -> void;
    };

    template <crypto::compression_format Format> class decompressor {
      private:
        struct state;

        std::unique_ptr<decompressor::state> m_state;

        explicit decompressor(std::unique_ptr<decompressor::state> state) noexcept;

      public:
        static auto make(std::optional<std::uint8_t> window_bits = std::nullopt)
            -> std::expected<decompressor, rei::error>;
        decompressor(decompressor&& other) noexcept;
        auto operator=(decompressor&& other) noexcept -> decompressor&;
        ~decompressor();

        auto decompress_chunk(std::span<const std::byte> data, std::vector<std::byte>& out,
                              std::optional<std::size_t> max_size) -> std::expected<bool, rei::error>;
        auto reset() noexcept -> void;
    };

    template <crypto::compression_format Format>
    auto compress(std::span<const std::byte> data, const crypto::compress_options& options = {})
        -> std::expected<std::vector<std::byte>, rei::error> {
        std::vector<std::byte> out;

        return crypto::compressor<Format>::make(options)
            .and_then([&](crypto::compressor<Format> made) -> std::expected<void, rei::error> {
                return made.compress_chunk(data, true, out);
            })
            .transform([&] -> std::vector<std::byte> {
                out.shrink_to_fit();
                return std::move(out);
            });
    }

    template <crypto::compression_format Format>
    auto decompress(std::span<const std::byte> data, std::optional<std::size_t> max_size)
        -> std::expected<std::vector<std::byte>, rei::error> {
        std::vector<std::byte> out;

        return crypto::decompressor<Format>::make()
            .and_then([&](crypto::decompressor<Format> made) -> std::expected<bool, rei::error> {
                return made.decompress_chunk(data, out, max_size);
            })
            .and_then([&](bool ended) -> std::expected<std::vector<std::byte>, rei::error> {
                if (!ended) {
                    return std::unexpected(
                        rei::error{crypto::error_code::truncated_data, "input that ends inside a stream"});
                }

                return std::move(out);
            });
    }
} // namespace rei::crypto
