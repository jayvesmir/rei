#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <system_error>
#include <utility>
#include <vector>

#include <zstd.h>
#include <zstd_errors.h>

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/crypto/compression/stream.hpp"
#include "rei/crypto/error_code.hpp"

namespace rei::crypto {
    namespace {
        constexpr auto largest_compressing_window = std::uint8_t{27};
        constexpr auto default_read_window = std::uint8_t{27};
        constexpr auto smallest_output = 1024uz;

        auto zstd_failure(std::size_t result, std::error_code otherwise) -> rei::error {
            if (ZSTD_getErrorCode(result) == ZSTD_error_memory_allocation) {
                return rei::error{std::make_error_code(std::errc::not_enough_memory),
                                  "zstd can't allocate its buffers"};
            }

            return rei::error{otherwise, std::format("zstd: {}", ZSTD_getErrorName(result))};
        }
    } // namespace

    template <> struct compressor<compression_format::zstd>::state {
      private:
        std::unique_ptr<ZSTD_CCtx, decltype(&ZSTD_freeCCtx)> m_context{ZSTD_createCCtx(), ZSTD_freeCCtx};

      public:
        static auto make(const crypto::compress_options& options)
            -> std::expected<std::unique_ptr<state>, rei::error> {
            const auto level = options.level.value_or(ZSTD_CLEVEL_DEFAULT);
            if (level < ZSTD_minCLevel() || level > ZSTD_maxCLevel()) {
                return std::unexpected(rei::error{
                    core::error_code::invalid_argument,
                    std::format("a zstd level outside {} to {}", ZSTD_minCLevel(), ZSTD_maxCLevel()),
                });
            }
            const auto windows = ZSTD_cParam_getBounds(ZSTD_c_windowLog);
            if (options.window_bits && (std::cmp_less(*options.window_bits, windows.lowerBound) ||
                                        *options.window_bits > largest_compressing_window)) {
                return std::unexpected(rei::error{
                    core::error_code::invalid_argument,
                    std::format("a zstd window outside {} to {} bits", windows.lowerBound,
                                largest_compressing_window),
                });
            }

            auto made = std::make_unique<state>();
            if (!made->m_context) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::not_enough_memory),
                                                  "zstd can't allocate a compressor"});
            }

            auto set = ZSTD_CCtx_setParameter(made->m_context.get(), ZSTD_c_compressionLevel, level);
            if (ZSTD_isError(set) == 0) {
                set = ZSTD_CCtx_setParameter(made->m_context.get(), ZSTD_c_checksumFlag, 1);
            }
            if (ZSTD_isError(set) == 0 && options.window_bits) {
                set = ZSTD_CCtx_setParameter(made->m_context.get(), ZSTD_c_windowLog, *options.window_bits);
            }
            if (ZSTD_isError(set) != 0) {
                return std::unexpected(rei::error{core::error_code::invalid_argument,
                                                  std::format("zstd: {}", ZSTD_getErrorName(set))});
            }

            return made;
        }

        auto compress_chunk(std::span<const std::byte> data, crypto::chunk_mode mode,
                            std::vector<std::byte>& out) -> std::expected<void, rei::error> {
            auto directive = ZSTD_e_continue;
            if (mode == chunk_mode::flush) {
                directive = ZSTD_e_flush;
            } else if (mode == chunk_mode::end) {
                directive = ZSTD_e_end;
            }

            ZSTD_inBuffer input{.src = data.data(), .size = data.size(), .pos = 0};
            while (true) {
                const auto used = out.size();
                const auto room = std::max(ZSTD_compressBound(input.size - input.pos), smallest_output);
                out.resize(used + room);
                ZSTD_outBuffer output{.dst = std::span{out}.subspan(used).data(), .size = room, .pos = 0};

                const auto left = ZSTD_compressStream2(m_context.get(), &output, &input, directive);
                out.resize(used + output.pos);
                if (ZSTD_isError(left) != 0) {
                    return std::unexpected(zstd_failure(left, core::error_code::invalid_argument));
                }
                if (left == 0 || (mode == chunk_mode::collect && input.pos == input.size)) {
                    return {};
                }
            }
        }

        auto reset() noexcept -> void { ZSTD_CCtx_reset(m_context.get(), ZSTD_reset_session_only); }
    };

    template <> struct decompressor<compression_format::zstd>::state {
      private:
        std::unique_ptr<ZSTD_DCtx, decltype(&ZSTD_freeDCtx)> m_context{ZSTD_createDCtx(), ZSTD_freeDCtx};
        crypto::stream_state m_reached{stream_state::open};

      public:
        static auto make(std::optional<std::uint8_t> window_bits)
            -> std::expected<std::unique_ptr<state>, rei::error> {
            const auto bits = window_bits.value_or(default_read_window);
            const auto windows = ZSTD_dParam_getBounds(ZSTD_d_windowLogMax);
            if (std::cmp_less(bits, windows.lowerBound) || std::cmp_greater(bits, windows.upperBound)) {
                return std::unexpected(rei::error{
                    core::error_code::invalid_argument,
                    std::format("a zstd window outside {} to {} bits", windows.lowerBound,
                                windows.upperBound),
                });
            }

            auto made = std::make_unique<state>();
            if (!made->m_context) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::not_enough_memory),
                                                  "zstd can't allocate a decompressor"});
            }

            const auto set = ZSTD_DCtx_setParameter(made->m_context.get(), ZSTD_d_windowLogMax, bits);
            if (ZSTD_isError(set) != 0) {
                return std::unexpected(rei::error{core::error_code::invalid_argument,
                                                  std::format("zstd: {}", ZSTD_getErrorName(set))});
            }

            return made;
        }

        auto decompress_chunk(std::span<const std::byte> data, std::vector<std::byte>& out,
                              std::optional<std::size_t> max_size, std::size_t& produced)
            -> std::expected<crypto::stream_state, rei::error> {
            if (data.empty()) {
                return m_reached;
            }

            m_reached = stream_state::open;
            ZSTD_inBuffer input{.src = data.data(), .size = data.size(), .pos = 0};
            auto room = std::max(data.size() * 4, smallest_output);
            while (true) {
                auto offered = room;
                if (max_size && *max_size - produced < room) {
                    offered = *max_size - produced + 1;
                }

                const auto used = out.size();
                out.resize(used + offered);
                ZSTD_outBuffer output{.dst = std::span{out}.subspan(used).data(), .size = offered, .pos = 0};

                const auto hint = ZSTD_decompressStream(m_context.get(), &output, &input);
                out.resize(used + output.pos);
                produced += output.pos;

                if (ZSTD_isError(hint) != 0) {
                    return std::unexpected(zstd_failure(hint, error_code::corrupt_data));
                }
                if (max_size && produced > *max_size) {
                    return std::unexpected(rei::error{error_code::output_too_large,
                                                      std::format("max_size is {} bytes", *max_size)});
                }

                const auto consumed = input.pos == input.size;
                if (hint == 0) {
                    if (consumed) {
                        m_reached = stream_state::ended;
                        return m_reached;
                    }

                    continue;
                }

                if (consumed && output.pos < output.size) {
                    return m_reached;
                }
                if (output.pos == output.size) {
                    room *= 2;
                }
            }
        }

        auto reset() noexcept -> void {
            ZSTD_DCtx_reset(m_context.get(), ZSTD_reset_session_only);
            m_reached = stream_state::open;
        }
    };

    template class compressor<compression_format::zstd>;
    template class decompressor<compression_format::zstd>;
} // namespace rei::crypto
