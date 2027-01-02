#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <zlib.h>

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/crypto/compression/stream.hpp"
#include "rei/crypto/error_code.hpp"

namespace rei::crypto {
    namespace {
        constexpr auto default_level = std::int32_t{6};
        constexpr auto default_window_bits = std::uint8_t{15};
        constexpr auto unknown_operating_system = 255;
        constexpr auto largest_piece = std::size_t{std::numeric_limits<uInt>::max()};
        constexpr auto smallest_deflate_output = 64uz;
        constexpr auto smallest_inflate_output = 1024uz;

        constexpr std::array empty_stored_block{
            std::byte{0x00}, std::byte{0x00}, std::byte{0x00}, std::byte{0xFF}, std::byte{0xFF},
        };

        template <crypto::compression_format Format>
        constexpr auto window_argument(std::uint8_t window_bits) -> std::int32_t {
            if constexpr (Format == compression_format::deflate) {
                return -window_bits;
            } else if constexpr (Format == compression_format::gzip) {
                return window_bits + 16;
            } else {
                return window_bits;
            }
        }
    } // namespace

    template <crypto::compression_format Format> struct compressor<Format>::state {
      private:
        z_stream m_stream{};
        gz_header m_header{};

      public:
        static auto make(const crypto::compress_options& options)
            -> std::expected<std::unique_ptr<state>, rei::error> {
            const auto level = options.level.value_or(default_level);
            const auto window_bits = options.window_bits.value_or(default_window_bits);
            if (level < Z_NO_COMPRESSION || level > Z_BEST_COMPRESSION) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument, "a zlib level outside 0 to 9"});
            }
            if (window_bits < 9 || window_bits > 15) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument, "a DEFLATE window outside 9 to 15 bits"});
            }

            auto made = std::make_unique<state>();
            const auto memory_level = std::max(5, window_bits - 7);
            if (deflateInit2(&made->m_stream, level, Z_DEFLATED, window_argument<Format>(window_bits),
                             memory_level, Z_DEFAULT_STRATEGY) != Z_OK) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::not_enough_memory),
                                                  "zlib can't allocate a compressor"});
            }
            if constexpr (Format == compression_format::gzip) {
                made->m_header.os = unknown_operating_system;
                deflateSetHeader(&made->m_stream, &made->m_header);
            }

            return made;
        }

        ~state() { deflateEnd(&m_stream); }

        auto compress_chunk(std::span<const std::byte> data, crypto::chunk_mode mode,
                            std::vector<std::byte>& out) -> std::expected<void, rei::error> {
            const auto start = out.size();

            auto rest = data;
            do {
                const auto piece = rest.first(std::min(rest.size(), largest_piece));
                rest = rest.subspan(piece.size());

                auto flush = Z_NO_FLUSH;
                if (rest.empty() && mode == chunk_mode::flush) {
                    flush = Z_SYNC_FLUSH;
                } else if (rest.empty() && mode == chunk_mode::end) {
                    flush = Z_FINISH;
                }

                m_stream.next_in = reinterpret_cast<const Bytef*>(piece.data());
                m_stream.avail_in = static_cast<uInt>(piece.size());
                while (true) {
                    const auto used = out.size();
                    const auto room = std::clamp<std::size_t>(deflateBound(&m_stream, m_stream.avail_in),
                                                              smallest_deflate_output, largest_piece);
                    out.resize(used + room);
                    m_stream.next_out = reinterpret_cast<Bytef*>(std::span{out}.subspan(used).data());
                    m_stream.avail_out = static_cast<uInt>(room);

                    const auto code = deflate(&m_stream, flush);
                    out.resize(out.size() - m_stream.avail_out);
                    if (code == Z_STREAM_ERROR) {
                        return std::unexpected(rei::error{core::error_code::invalid_argument,
                                                          "zlib rejected the compressor's state"});
                    }

                    const auto done = flush == Z_FINISH ? code == Z_STREAM_END
                                                        : m_stream.avail_in == 0 && m_stream.avail_out != 0;
                    if (done) {
                        break;
                    }
                }
            } while (!rest.empty());

            if (mode == chunk_mode::flush && out.size() == start) {
                out.insert(out.end(), empty_stored_block.begin(), empty_stored_block.end());
            }
            if (mode == chunk_mode::end) {
                reset();
            }

            return {};
        }

        auto reset() noexcept -> void {
            deflateReset(&m_stream);
            if constexpr (Format == compression_format::gzip) {
                deflateSetHeader(&m_stream, &m_header);
            }
        }
    };

    template <crypto::compression_format Format> struct decompressor<Format>::state {
      private:
        z_stream m_stream{};
        std::uint8_t m_window_bits{};
        crypto::stream_state m_reached{stream_state::open};

      public:
        static auto make(std::optional<std::uint8_t> window_bits)
            -> std::expected<std::unique_ptr<state>, rei::error> {
            const auto bits = window_bits.value_or(default_window_bits);
            if (bits < 8 || bits > 15) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument, "a DEFLATE window outside 8 to 15 bits"});
            }

            auto made = std::make_unique<state>();
            made->m_window_bits = bits;
            if (inflateInit2(&made->m_stream, window_argument<Format>(bits)) != Z_OK) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::not_enough_memory),
                                                  "zlib can't allocate a decompressor"});
            }

            return made;
        }

        ~state() { inflateEnd(&m_stream); }

        auto decompress_chunk(std::span<const std::byte> data, std::vector<std::byte>& out,
                              std::optional<std::size_t> max_size, std::size_t& produced)
            -> std::expected<crypto::stream_state, rei::error> {
            if (data.empty()) {
                return m_reached;
            }
            if (Format == compression_format::zlib && m_reached == stream_state::ended) {
                return std::unexpected(
                    rei::error{error_code::corrupt_data, "bytes after the end of a zlib stream"});
            }

            m_reached = stream_state::open;
            auto rest = data;
            auto room = std::clamp(data.size() * 4, smallest_inflate_output, largest_piece);
            do {
                const auto piece = rest.first(std::min(rest.size(), largest_piece));
                rest = rest.subspan(piece.size());
                m_stream.next_in = reinterpret_cast<const Bytef*>(piece.data());
                m_stream.avail_in = static_cast<uInt>(piece.size());

                while (true) {
                    auto offered = room;
                    if (max_size && *max_size - produced < room) {
                        offered = *max_size - produced + 1;
                    }

                    const auto used = out.size();
                    out.resize(used + offered);
                    m_stream.next_out = reinterpret_cast<Bytef*>(std::span{out}.subspan(used).data());
                    m_stream.avail_out = static_cast<uInt>(offered);

                    const auto code = inflate(&m_stream, Z_NO_FLUSH);
                    out.resize(out.size() - m_stream.avail_out);
                    produced += offered - m_stream.avail_out;

                    if (code == Z_NEED_DICT || code == Z_DATA_ERROR) {
                        const auto rule = code == Z_NEED_DICT
                                              ? std::string_view{"a preset dictionary is needed"}
                                              : m_stream.msg;
                        return std::unexpected(
                            rei::error{error_code::corrupt_data, std::format("zlib: {}", rule)});
                    }
                    if (code == Z_MEM_ERROR) {
                        return std::unexpected(rei::error{std::make_error_code(std::errc::not_enough_memory),
                                                          "zlib can't allocate a window"});
                    }
                    if (code == Z_STREAM_ERROR) {
                        return std::unexpected(rei::error{core::error_code::invalid_argument,
                                                          "zlib rejected the decompressor's state"});
                    }
                    if (max_size && produced > *max_size) {
                        return std::unexpected(rei::error{error_code::output_too_large,
                                                          std::format("max_size is {} bytes", *max_size)});
                    }

                    if (code == Z_STREAM_END) {
                        const auto more = m_stream.avail_in > 0 || !rest.empty();
                        if constexpr (Format == compression_format::zlib) {
                            if (more) {
                                return std::unexpected(rei::error{error_code::corrupt_data,
                                                                  "bytes after the end of a zlib stream"});
                            }
                        } else if constexpr (Format == compression_format::gzip) {
                            inflateReset(&m_stream);
                        } else {
                            std::vector<Bytef> window(1uz << m_window_bits);
                            auto kept = uInt{};
                            inflateGetDictionary(&m_stream, window.data(), &kept);
                            inflateReset(&m_stream);
                            inflateSetDictionary(&m_stream, window.data(), kept);
                        }

                        m_reached = more ? stream_state::open : stream_state::ended;
                        if (m_stream.avail_in == 0) {
                            break;
                        }

                        continue;
                    }

                    if (m_stream.avail_in == 0 && m_stream.avail_out != 0) {
                        break;
                    }
                    if (m_stream.avail_out == 0) {
                        room = std::min(room * 2, largest_piece);
                    }
                }
            } while (!rest.empty());

            return m_reached;
        }

        auto reset() noexcept -> void {
            inflateReset(&m_stream);
            m_reached = stream_state::open;
        }
    };

    template class compressor<compression_format::deflate>;
    template class compressor<compression_format::zlib>;
    template class compressor<compression_format::gzip>;

    template class decompressor<compression_format::deflate>;
    template class decompressor<compression_format::zlib>;
    template class decompressor<compression_format::gzip>;
} // namespace rei::crypto
