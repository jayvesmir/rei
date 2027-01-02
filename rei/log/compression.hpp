#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/log/detail/output.hpp"
#include "rei/log/file.hpp"

namespace rei::log {
    template <crypto::compression_format Format>
        requires(Format == crypto::compression_format::gzip || Format == crypto::compression_format::zstd ||
                 Format == crypto::compression_format::brotli)
    [[nodiscard]] auto compressed(const crypto::compress_options& options = {}) -> log::archiver {
        auto extension = std::string{".gz"};
        if constexpr (Format == crypto::compression_format::zstd) {
            extension = ".zst";
        } else if constexpr (Format == crypto::compression_format::brotli) {
            extension = ".br";
        }

        const auto pack = [options](const std::filesystem::path& from,
                                    const std::filesystem::path& into) -> std::expected<void, rei::error> {
            const auto source = detail::system_file::reading(from);
            if (!source) {
                return std::unexpected(
                    rei::error{source.error(), "failed to open " + core::detail::path_text(from)});
            }
            const auto target = detail::system_file::replacing(into);
            if (!target) {
                return std::unexpected(
                    rei::error{target.error(), "failed to open " + core::detail::path_text(into)});
            }
            auto compressor = crypto::compressor<Format>::make(options);
            if (!compressor) {
                return std::unexpected(compressor.error());
            }

            constexpr auto step_size = 64uz * 1'024;
            auto step = std::vector<std::byte>(step_size);
            auto packed = std::vector<std::byte>{};
            for (auto last = false; !last;) {
                if (detail::packing_stopped()) {
                    return std::unexpected(rei::error{std::make_error_code(std::errc::operation_canceled),
                                                      "stopped packing " + core::detail::path_text(from)});
                }

                const auto size = source->read(step);
                if (!size) {
                    return std::unexpected(
                        rei::error{size.error(), "failed to read " + core::detail::path_text(from)});
                }
                last = *size == 0;

                packed.clear();
                const auto mode = last ? crypto::chunk_mode::end : crypto::chunk_mode::collect;
                if (auto done = compressor->compress_chunk(std::span{step}.first(*size), mode, packed);
                    !done) {
                    return done;
                }

                auto rest = std::span<const std::byte>{packed};
                if (const auto failed = target->write(rest)) {
                    return std::unexpected(
                        rei::error{failed, "failed to write " + core::detail::path_text(into)});
                }
            }

            return {};
        };

        return {
            .extension = std::move(extension),
            .pack = pack,
        };
    }
} // namespace rei::log
