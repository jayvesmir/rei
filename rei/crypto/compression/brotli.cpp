#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <system_error>
#include <vector>

#include <brotli/decode.h>
#include <brotli/encode.h>

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/crypto/compression/stream.hpp"
#include "rei/crypto/error_code.hpp"

namespace rei::crypto {
    namespace {
        constexpr auto default_quality = std::int32_t{5};
        constexpr auto smallest_output = 1024uz;
    } // namespace

    template <> struct compressor<compression_format::brotli>::state {
      private:
        std::unique_ptr<BrotliEncoderState, decltype(&BrotliEncoderDestroyInstance)> m_encoder{
            nullptr,
            BrotliEncoderDestroyInstance,
        };
        std::uint32_t m_quality{};
        std::uint32_t m_window_bits{};

      public:
        static auto make(const crypto::compress_options& options)
            -> std::expected<std::unique_ptr<state>, rei::error> {
            const auto quality = options.level.value_or(default_quality);
            const auto window_bits = options.window_bits.value_or(BROTLI_DEFAULT_WINDOW);
            if (quality < BROTLI_MIN_QUALITY || quality > BROTLI_MAX_QUALITY) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument, "a brotli quality outside 0 to 11"});
            }
            if (window_bits < BROTLI_MIN_WINDOW_BITS || window_bits > BROTLI_MAX_WINDOW_BITS) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument, "a brotli window outside 10 to 24 bits"});
            }

            auto made = std::make_unique<state>();
            made->m_quality = static_cast<std::uint32_t>(quality);
            made->m_window_bits = window_bits;

            return made->start().transform([&] -> std::unique_ptr<state> { return std::move(made); });
        }

        auto start() -> std::expected<void, rei::error> {
            m_encoder.reset(BrotliEncoderCreateInstance(nullptr, nullptr, nullptr));
            if (!m_encoder ||
                BrotliEncoderSetParameter(m_encoder.get(), BROTLI_PARAM_QUALITY, m_quality) == BROTLI_FALSE ||
                BrotliEncoderSetParameter(m_encoder.get(), BROTLI_PARAM_LGWIN, m_window_bits) ==
                    BROTLI_FALSE) {
                m_encoder.reset();
                return std::unexpected(rei::error{std::make_error_code(std::errc::not_enough_memory),
                                                  "brotli can't allocate an encoder"});
            }

            return {};
        }

        auto compress_chunk(std::span<const std::byte> data, bool last, std::vector<std::byte>& out)
            -> std::expected<void, rei::error> {
            if (!m_encoder) {
                if (auto started = start(); !started) {
                    return started;
                }
            }

            const auto operation = last ? BROTLI_OPERATION_FINISH : BROTLI_OPERATION_FLUSH;
            auto available_in = data.size();
            const auto* next_in = reinterpret_cast<const std::uint8_t*>(data.data());
            while (true) {
                const auto used = out.size();
                const auto room = std::max(BrotliEncoderMaxCompressedSize(available_in), smallest_output);
                out.resize(used + room);
                auto available_out = room;
                auto* next_out = reinterpret_cast<std::uint8_t*>(std::span{out}.subspan(used).data());

                const auto compressed = BrotliEncoderCompressStream(
                    m_encoder.get(), operation, &available_in, &next_in, &available_out, &next_out, nullptr);
                out.resize(used + room - available_out);
                if (compressed == BROTLI_FALSE) {
                    return std::unexpected(rei::error{std::make_error_code(std::errc::not_enough_memory),
                                                      "brotli's m_encoder failed"});
                }

                const auto flushed =
                    available_in == 0 && BrotliEncoderHasMoreOutput(m_encoder.get()) == BROTLI_FALSE;
                if (flushed && (!last || BrotliEncoderIsFinished(m_encoder.get()) != BROTLI_FALSE)) {
                    break;
                }
            }

            if (last) {
                m_encoder.reset();
            }

            return {};
        }

        auto reset() noexcept -> void { m_encoder.reset(); }
    };

    template <> struct decompressor<compression_format::brotli>::state {
      private:
        std::unique_ptr<BrotliDecoderState, decltype(&BrotliDecoderDestroyInstance)> m_decoder{
            nullptr,
            BrotliDecoderDestroyInstance,
        };
        bool m_ended{};

      public:
        static auto make(std::optional<std::uint8_t> window_bits)
            -> std::expected<std::unique_ptr<state>, rei::error> {
            if (window_bits && *window_bits != BROTLI_MAX_WINDOW_BITS) {
                return std::unexpected(rei::error{core::error_code::invalid_argument,
                                                  "a brotli m_decoder takes no window limit, only 24 bits"});
            }

            auto made = std::make_unique<state>();
            return made->start().transform([&] -> std::unique_ptr<state> { return std::move(made); });
        }

        auto start() -> std::expected<void, rei::error> {
            m_decoder.reset(BrotliDecoderCreateInstance(nullptr, nullptr, nullptr));
            if (!m_decoder) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::not_enough_memory),
                                                  "brotli can't allocate a decoder"});
            }

            return {};
        }

        auto decompress_chunk(std::span<const std::byte> data, std::vector<std::byte>& out,
                              std::optional<std::size_t> max_size) -> std::expected<bool, rei::error> {
            if (data.empty()) {
                return m_ended;
            }
            if (m_ended) {
                return std::unexpected(
                    rei::error{error_code::corrupt_data, "bytes after the end of a brotli stream"});
            }
            if (!m_decoder) {
                if (auto started = start(); !started) {
                    return std::unexpected(started.error());
                }
            }

            auto available_in = data.size();
            const auto* next_in = reinterpret_cast<const std::uint8_t*>(data.data());
            auto produced = 0uz;
            auto room = std::max(data.size() * 4, smallest_output);
            while (true) {
                auto offered = room;
                if (max_size && *max_size - produced < room) {
                    offered = *max_size - produced + 1;
                }

                const auto used = out.size();
                out.resize(used + offered);
                auto available_out = offered;
                auto* next_out = reinterpret_cast<std::uint8_t*>(std::span{out}.subspan(used).data());

                const auto result = BrotliDecoderDecompressStream(m_decoder.get(), &available_in, &next_in,
                                                                  &available_out, &next_out, nullptr);
                out.resize(used + offered - available_out);
                produced += offered - available_out;

                if (result == BROTLI_DECODER_RESULT_ERROR) {
                    const auto code = BrotliDecoderGetErrorCode(m_decoder.get());
                    if (code <= BROTLI_DECODER_ERROR_ALLOC_CONTEXT_MODES &&
                        code >= BROTLI_DECODER_ERROR_ALLOC_BLOCK_TYPE_TREES) {
                        return std::unexpected(rei::error{std::make_error_code(std::errc::not_enough_memory),
                                                          "brotli can't allocate"});
                    }

                    return std::unexpected(rei::error{
                        error_code::corrupt_data, std::format("brotli: {}", BrotliDecoderErrorString(code))});
                }
                if (max_size && produced > *max_size) {
                    return std::unexpected(rei::error{error_code::output_too_large, "output past max_size"});
                }

                if (result == BROTLI_DECODER_RESULT_SUCCESS) {
                    if (available_in > 0) {
                        return std::unexpected(
                            rei::error{error_code::corrupt_data, "bytes after the end of a brotli stream"});
                    }

                    m_ended = true;
                    return true;
                }
                if (result == BROTLI_DECODER_RESULT_NEEDS_MORE_INPUT) {
                    return false;
                }

                room *= 2;
            }
        }

        auto reset() noexcept -> void {
            m_decoder.reset();
            m_ended = false;
        }
    };

    template class compressor<compression_format::brotli>;
    template class decompressor<compression_format::brotli>;
} // namespace rei::crypto
