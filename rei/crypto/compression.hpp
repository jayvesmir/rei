#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/detail/formatters.hpp"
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

    [[nodiscard]] constexpr auto to_string(crypto::compression_format format) noexcept -> std::string_view {
        switch (format) {
        case compression_format::deflate:
            return "deflate";
        case compression_format::zlib:
            return "zlib";
        case compression_format::gzip:
            return "gzip";
        case compression_format::zstd:
            return "zstd";
        case compression_format::brotli:
            return "brotli";
        }

        std::unreachable();
    }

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
        [[nodiscard]] static auto make(const crypto::compress_options& options = {})
            -> std::expected<compressor, rei::error>;
        compressor(compressor&& other) noexcept;
        auto operator=(compressor&& other) noexcept -> compressor&;
        ~compressor();

        [[nodiscard]] auto compress_chunk(std::span<const std::byte> data, bool last,
                                          std::vector<std::byte>& out) -> std::expected<void, rei::error>;
        auto reset() noexcept -> void;
    };

    template <crypto::compression_format Format> class decompressor {
      private:
        struct state;

        std::unique_ptr<decompressor::state> m_state;

        explicit decompressor(std::unique_ptr<decompressor::state> state) noexcept;

      public:
        [[nodiscard]] static auto make(std::optional<std::uint8_t> window_bits = std::nullopt)
            -> std::expected<decompressor, rei::error>;
        decompressor(decompressor&& other) noexcept;
        auto operator=(decompressor&& other) noexcept -> decompressor&;
        ~decompressor();

        [[nodiscard]] auto decompress_chunk(std::span<const std::byte> data, std::vector<std::byte>& out,
                                            std::optional<std::size_t> max_size)
            -> std::expected<bool, rei::error>;
        auto reset() noexcept -> void;
    };

    template <crypto::compression_format Format>
    [[nodiscard]] auto compress(std::span<const std::byte> data, const crypto::compress_options& options = {})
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
    [[nodiscard]] auto decompress(std::span<const std::byte> data, std::optional<std::size_t> max_size)
        -> std::expected<std::vector<std::byte>, rei::error> {
        std::vector<std::byte> out;

        return crypto::decompressor<Format>::make()
            .and_then([&](crypto::decompressor<Format> made) -> std::expected<bool, rei::error> {
                return made.decompress_chunk(data, out, max_size);
            })
            .and_then([&](bool ended) -> std::expected<std::vector<std::byte>, rei::error> {
                if (!ended) {
                    return std::unexpected(rei::error{crypto::error_code::truncated_data});
                }

                return std::move(out);
            });
    }
} // namespace rei::crypto

template <> struct std::formatter<rei::crypto::compression_format> : rei::core::detail::enum_formatter {};
