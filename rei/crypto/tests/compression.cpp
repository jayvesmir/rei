#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/core/tests.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/crypto/error_code.hpp"

namespace rei::crypto::tests {
    namespace {
        template <crypto::compression_format Format, std::int32_t LowestLevel, std::int32_t HighestLevel,
                  std::uint8_t NarrowestWindow, std::uint8_t WidestWindow, std::uint8_t NarrowestReadWindow,
                  std::uint8_t WidestReadWindow>
        struct format_limits {
            static constexpr auto format = Format;
            static constexpr auto lowest_level = LowestLevel;
            static constexpr auto highest_level = HighestLevel;
            static constexpr auto narrowest_window = NarrowestWindow;
            static constexpr auto widest_window = WidestWindow;
            static constexpr auto narrowest_read_window = NarrowestReadWindow;
            static constexpr auto widest_read_window = WidestReadWindow;
        };

        using formats = testing::Types<format_limits<compression_format::deflate, 0, 9, 9, 15, 8, 15>,
                                       format_limits<compression_format::zlib, 0, 9, 9, 15, 8, 15>,
                                       format_limits<compression_format::gzip, 0, 9, 9, 15, 8, 15>,
                                       format_limits<compression_format::zstd, -131072, 22, 10, 27, 10, 31>,
                                       format_limits<compression_format::brotli, 0, 11, 10, 24, 24, 24>>;

        template <typename Limits> class compression : public testing::Test {};

        auto unhex(std::string_view text) -> std::vector<std::byte> {
            std::vector<std::byte> out;
            for (auto i = 0uz; i + 1 < text.size(); i += 3) {
                const auto digit = [&](std::size_t position) -> std::uint8_t {
                    const auto letter = text[position];
                    return static_cast<std::uint8_t>(letter <= '9' ? letter - '0' : (letter - 'a') + 10);
                };
                out.push_back(static_cast<std::byte>((digit(i) << 4u) | digit(i + 1)));
            }

            return out;
        }

        auto bytes_of(std::string_view text) -> std::vector<std::byte> {
            const auto view = std::as_bytes(std::span{text});
            return {view.begin(), view.end()};
        }

        auto join(std::span<const std::byte> first, std::span<const std::byte> second)
            -> std::vector<std::byte> {
            std::vector<std::byte> out{first.begin(), first.end()};
            out.insert(out.end(), second.begin(), second.end());
            return out;
        }

        auto sample(std::size_t size) -> std::vector<std::byte> {
            constexpr std::string_view record = R"({"id":17,"name":"rei","tags":["websocket","deflate"]})";

            std::vector<std::byte> out;
            auto seed = std::uint32_t{12345};
            while (out.size() < size) {
                const auto text = std::as_bytes(std::span{record});
                out.insert(out.end(), text.begin(), text.end());
                for (auto i = 0uz; i < 24; i++) {
                    seed = (seed * 1664525u) + 1013904223u;
                    out.push_back(static_cast<std::byte>(seed >> 24u));
                }
            }

            out.resize(size);
            return out;
        }
    } // namespace

    TYPED_TEST_SUITE(compression, formats);

    TYPED_TEST(compression, round_trips_at_the_ends_of_its_level_and_window_ranges) {
        constexpr auto format = TypeParam::format;
        const auto data = sample(64uz * 1024);

        for (const auto& options : {
                 crypto::compress_options(),
                 crypto::compress_options{.level = TypeParam::lowest_level},
                 crypto::compress_options{.level = TypeParam::highest_level},
                 crypto::compress_options{.window_bits = TypeParam::narrowest_window},
                 crypto::compress_options{.window_bits = TypeParam::widest_window},
             }) {
            const auto packed = crypto::compress<format>(data, options);
            ASSERT_TRUE(packed) << packed.error();

            const auto unpacked = crypto::decompress<format>(*packed, std::nullopt);
            ASSERT_TRUE(unpacked) << unpacked.error();
            EXPECT_EQ(*unpacked, data);
        }
        EXPECT_LT(crypto::compress<format>(data)->capacity(), data.size() / 2);

        const auto empty = crypto::compress<format>({});
        ASSERT_TRUE(empty) << empty.error();
        const auto nothing = crypto::decompress<format>(*empty, 0);
        ASSERT_TRUE(nothing) << nothing.error();
        EXPECT_TRUE(nothing->empty());
    }

    TYPED_TEST(compression, options_outside_the_formats_ranges_are_invalid_arguments) {
        constexpr auto format = TypeParam::format;
        const auto invalid = std::unexpected(rei::error{core::error_code::invalid_argument});

        EXPECT_EQ(crypto::compressor<format>::make({.level = TypeParam::lowest_level - 1}), invalid);
        EXPECT_EQ(crypto::compressor<format>::make({.level = TypeParam::highest_level + 1}), invalid);
        EXPECT_EQ(crypto::compressor<format>::make({.window_bits = TypeParam::narrowest_window - 1}),
                  invalid);
        EXPECT_EQ(crypto::compressor<format>::make({.window_bits = TypeParam::widest_window + 1}), invalid);
        EXPECT_EQ(crypto::decompressor<format>::make(std::nullopt, TypeParam::narrowest_read_window - 1),
                  invalid);
        EXPECT_EQ(crypto::decompressor<format>::make(std::nullopt, TypeParam::widest_read_window + 1),
                  invalid);
        EXPECT_TRUE(crypto::decompressor<format>::make(std::nullopt, TypeParam::narrowest_read_window));
        EXPECT_TRUE(crypto::decompressor<format>::make(std::nullopt, TypeParam::widest_read_window));
    }

    TYPED_TEST(compression, input_cut_at_any_byte_inflates_the_same) {
        constexpr auto format = TypeParam::format;
        const auto data = sample(3000);
        const auto packed = crypto::compress<format>(data);
        ASSERT_TRUE(packed) << packed.error();

        for (auto cut = 0uz; cut <= packed->size(); cut++) {
            auto inflater = crypto::decompressor<format>::make(std::nullopt);
            ASSERT_TRUE(inflater) << inflater.error();

            std::vector<std::byte> out;
            const auto first = inflater->decompress_chunk(std::span{*packed}.first(cut), out);
            const auto second = inflater->decompress_chunk(std::span{*packed}.subspan(cut), out);
            ASSERT_TRUE(first && second) << cut;
            EXPECT_EQ(*first, cut == packed->size() ? stream_state::ended : stream_state::open) << cut;
            EXPECT_EQ(*second, stream_state::ended) << cut;
            EXPECT_EQ(out, data) << cut;
        }

        auto bytewise = crypto::decompressor<format>::make(std::nullopt);
        ASSERT_TRUE(bytewise) << bytewise.error();
        std::vector<std::byte> out;
        for (auto i = 0uz; i < packed->size(); i++) {
            ASSERT_TRUE(bytewise->decompress_chunk(std::span{*packed}.subspan(i, 1), out));
        }
        EXPECT_EQ(out, data);
    }

    TYPED_TEST(compression, a_flushed_chunk_is_decodable_when_it_returns_and_an_end_starts_a_new_stream) {
        constexpr auto format = TypeParam::format;
        const auto data = sample(20uz * 1024);
        auto deflater = crypto::compressor<format>::make();
        auto inflater = crypto::decompressor<format>::make(std::nullopt);
        ASSERT_TRUE(deflater && inflater);

        std::vector<std::byte> packed;
        std::vector<std::byte> unpacked;
        for (auto offset = 0uz; offset < data.size(); offset += 5000) {
            const auto chunk = std::span{data}.subspan(offset, std::min(5000uz, data.size() - offset));

            const auto before = packed.size();
            ASSERT_TRUE(deflater->compress_chunk(chunk, chunk_mode::flush, packed));
            EXPECT_EQ(inflater->decompress_chunk(std::span{packed}.subspan(before), unpacked),
                      stream_state::open);
            EXPECT_EQ(unpacked.size(), offset + chunk.size());
        }
        EXPECT_TRUE(std::ranges::equal(unpacked, data));

        const auto before = packed.size();
        ASSERT_TRUE(deflater->compress_chunk({}, chunk_mode::end, packed));
        EXPECT_EQ(inflater->decompress_chunk(std::span{packed}.subspan(before), unpacked),
                  stream_state::ended);
        EXPECT_EQ(inflater->decompress_chunk({}, unpacked), stream_state::ended);

        const auto hello = bytes_of("Hello");
        std::vector<std::byte> again;
        ASSERT_TRUE(deflater->compress_chunk(hello, chunk_mode::end, again));
        EXPECT_EQ(again, crypto::compress<format>(hello));
    }

    TYPED_TEST(compression, collected_chunks_come_out_at_a_flush_or_the_end_and_pack_better) {
        constexpr auto format = TypeParam::format;
        constexpr auto chunk_size = 100uz;
        const auto data = sample(20 * 1024);
        const auto half = data.size() / 2;
        auto collecting = crypto::compressor<format>::make();
        auto flushing = crypto::compressor<format>::make();
        auto inflater = crypto::decompressor<format>::make(std::nullopt);
        ASSERT_TRUE(collecting && flushing && inflater);

        std::vector<std::byte> collected;
        std::vector<std::byte> flushed;
        std::vector<std::byte> unpacked;
        auto read = 0uz;
        for (auto offset = 0uz; offset < data.size(); offset += chunk_size) {
            const auto chunk = std::span{data}.subspan(offset, std::min(chunk_size, data.size() - offset));
            ASSERT_TRUE(collecting->compress_chunk(chunk, chunk_mode::collect, collected));
            ASSERT_TRUE(flushing->compress_chunk(chunk, chunk_mode::flush, flushed));

            if (offset < half && offset + chunk_size >= half) {
                ASSERT_TRUE(collecting->compress_chunk({}, chunk_mode::flush, collected));
                EXPECT_EQ(inflater->decompress_chunk(collected, unpacked), stream_state::open);
                EXPECT_EQ(unpacked.size(), offset + chunk_size);
                read = collected.size();
            }
        }
        ASSERT_TRUE(collecting->compress_chunk({}, chunk_mode::end, collected));
        EXPECT_EQ(inflater->decompress_chunk(std::span{collected}.subspan(read), unpacked),
                  stream_state::ended);

        EXPECT_EQ(unpacked, data);
        EXPECT_LT(collected.size(), (flushed.size() * 9) / 10);
    }

    TYPED_TEST(compression, streams_back_to_back_are_one_input_only_where_the_format_says_so) {
        constexpr auto format = TypeParam::format;
        const auto corrupt = std::unexpected(rei::error{crypto::error_code::corrupt_data});
        const auto first = crypto::compress<format>(bytes_of("first "));
        const auto second = crypto::compress<format>(bytes_of("second"));
        ASSERT_TRUE(first && second);
        const auto both = join(*first, *second);

        auto inflater = crypto::decompressor<format>::make(std::nullopt);
        ASSERT_TRUE(inflater) << inflater.error();
        std::vector<std::byte> out;
        EXPECT_EQ(inflater->decompress_chunk({}, out), stream_state::open);

        if constexpr (format == compression_format::zlib || format == compression_format::brotli) {
            EXPECT_EQ(crypto::decompress<format>(both, std::nullopt), corrupt);

            EXPECT_EQ(inflater->decompress_chunk(*first, out), stream_state::ended);
            EXPECT_EQ(inflater->decompress_chunk(*second, out), corrupt);
        } else {
            EXPECT_EQ(crypto::decompress<format>(both, std::nullopt), bytes_of("first second"));

            EXPECT_EQ(inflater->decompress_chunk(*first, out), stream_state::ended);
            EXPECT_EQ(inflater->decompress_chunk({}, out), stream_state::ended);
            EXPECT_EQ(inflater->decompress_chunk(std::span{*second}.first(2), out), stream_state::open);
            EXPECT_EQ(inflater->decompress_chunk(std::span{*second}.subspan(2), out), stream_state::ended);
            EXPECT_EQ(out, bytes_of("first second"));
        }

        EXPECT_EQ(crypto::decompress<format>(join(*first, unhex("ff ff ff ff")), std::nullopt), corrupt);
    }

    TYPED_TEST(compression, the_output_limit_holds_at_n_and_fails_at_n_minus_one) {
        constexpr auto format = TypeParam::format;
        constexpr auto size = 1024uz * 1024;
        const auto too_large = std::unexpected(rei::error{crypto::error_code::output_too_large});
        const std::vector<std::byte> zeros(size);
        const auto bomb = crypto::compress<format>(zeros);
        ASSERT_TRUE(bomb) << bomb.error();
        EXPECT_LT(bomb->size(), 2048u);

        EXPECT_EQ(crypto::decompress<format>(*bomb, size), zeros);
        EXPECT_EQ(crypto::decompress<format>(*bomb, size - 1), too_large);

        for (const auto limit : {size, size - 1}) {
            auto inflater = crypto::decompressor<format>::make(limit);
            ASSERT_TRUE(inflater) << inflater.error();

            std::vector<std::byte> out;
            std::expected<crypto::stream_state, rei::error> state;
            for (auto i = 0uz; i < bomb->size() && state; i++) {
                state = inflater->decompress_chunk(std::span{*bomb}.subspan(i, 1), out);
            }

            if (limit == size) {
                EXPECT_EQ(state, stream_state::ended);
                EXPECT_EQ(out, zeros);
            } else {
                EXPECT_EQ(state, too_large);
                EXPECT_EQ(out.size(), size);
                EXPECT_EQ(inflater->decompress_chunk(*bomb, out), too_large);
                EXPECT_EQ(out.size(), size);
            }
        }
    }

    TYPED_TEST(compression, the_limit_counts_over_streams_back_to_back_until_a_reset_or_a_new_limit) {
        constexpr auto format = TypeParam::format;
        const auto too_large = std::unexpected(rei::error{crypto::error_code::output_too_large});
        const auto hello = crypto::compress<format>(bytes_of("Hello"));
        ASSERT_TRUE(hello) << hello.error();

        auto inflater = crypto::decompressor<format>::make(9);
        ASSERT_TRUE(inflater) << inflater.error();
        std::vector<std::byte> out;
        EXPECT_EQ(inflater->decompress_chunk(*hello, out), stream_state::ended);

        if constexpr (format != compression_format::zlib && format != compression_format::brotli) {
            EXPECT_EQ(inflater->decompress_chunk(*hello, out), too_large);
            EXPECT_EQ(crypto::decompress<format>(join(*hello, *hello), 9), too_large);

            inflater->reset();
            EXPECT_EQ(inflater->decompress_chunk(*hello, out), stream_state::ended);
            inflater->max_size(5);
            EXPECT_EQ(inflater->decompress_chunk(*hello, out), stream_state::ended);
            EXPECT_EQ(inflater->decompress_chunk(*hello, out), too_large);
        }

        inflater->reset();
        EXPECT_EQ(inflater->decompress_chunk(*hello, out), stream_state::ended);
    }

    TYPED_TEST(compression, after_a_failure_reset_leaves_nothing_of_the_last_input) {
        constexpr auto format = TypeParam::format;
        const auto too_large = std::unexpected(rei::error{crypto::error_code::output_too_large});
        const std::vector<std::byte> zeros(256uz * 1024);
        const auto bomb = crypto::compress<format>(zeros);
        const auto hello = crypto::compress<format>(bytes_of("Hello"));
        ASSERT_TRUE(bomb && hello);

        auto inflater = crypto::decompressor<format>::make(1000);
        ASSERT_TRUE(inflater) << inflater.error();
        std::vector<std::byte> out;
        {
            auto doomed = *bomb;
            EXPECT_EQ(inflater->decompress_chunk(doomed, out), too_large);
        }

        inflater->reset();
        out.clear();
        EXPECT_EQ(inflater->decompress_chunk(*hello, out), stream_state::ended);
        EXPECT_EQ(out, bytes_of("Hello"));
    }

    TYPED_TEST(compression, input_cut_short_anywhere_is_truncated_data) {
        constexpr auto format = TypeParam::format;
        const auto truncated = std::unexpected(rei::error{crypto::error_code::truncated_data});
        const auto packed = crypto::compress<format>(sample(500));
        ASSERT_TRUE(packed) << packed.error();

        for (auto size = 0uz; size < packed->size(); size++) {
            EXPECT_EQ(crypto::decompress<format>(std::span{*packed}.first(size), std::nullopt), truncated)
                << size;
        }
    }

    TYPED_TEST(compression, flipped_bits_fail_or_stay_within_the_limit) {
        constexpr auto format = TypeParam::format;
        constexpr auto limit = 4096uz;
        const auto packed = crypto::compress<format>(sample(2000));
        ASSERT_TRUE(packed) << packed.error();

        for (auto bit = 0uz; bit < packed->size() * 8; bit++) {
            auto damaged = *packed;
            damaged[bit / 8] ^= static_cast<std::byte>(1u << (bit % 8));

            const auto unpacked = crypto::decompress<format>(damaged, limit);
            if (unpacked) {
                EXPECT_LE(unpacked->size(), limit) << bit;
            }
        }
    }

    TEST(compression_deflate, writes_the_rfc_7692_examples_a_zlib_sender_produces) {
        constexpr std::array tail{std::byte{0x00}, std::byte{0x00}, std::byte{0xFF}, std::byte{0xFF}};
        auto deflater = crypto::compressor<compression_format::deflate>::make();
        ASSERT_TRUE(deflater) << deflater.error();

        const auto message = [&](std::string_view text) -> std::vector<std::byte> {
            std::vector<std::byte> out;
            EXPECT_TRUE(deflater->compress_chunk(bytes_of(text), chunk_mode::flush, out));
            EXPECT_TRUE(out.size() >= tail.size() &&
                        std::ranges::equal(std::span{out}.last(tail.size()), tail));
            out.resize(out.size() - std::min(out.size(), tail.size()));
            return out;
        };

        EXPECT_EQ(message("Hello"), unhex("f2 48 cd c9 c9 07 00"));
        EXPECT_EQ(message("Hello"), unhex("f2 00 11 00 00"));
        deflater->reset();
        EXPECT_EQ(message("Hello"), unhex("f2 48 cd c9 c9 07 00"));
        EXPECT_EQ(message(""), unhex("00"));
        EXPECT_EQ(message(""), unhex("00"));

        deflater->reset();
        std::vector<std::byte> pieces;
        ASSERT_TRUE(deflater->compress_chunk(bytes_of("He"), chunk_mode::flush, pieces));
        ASSERT_TRUE(deflater->compress_chunk(bytes_of("llo"), chunk_mode::flush, pieces));
        EXPECT_EQ(pieces, unhex("f2 48 05 00 00 00 ff ff ca c9 c9 07 00 00 00 ff ff"));
    }

    TEST(compression_deflate, reads_the_rfc_7692_examples_with_the_window_kept) {
        auto inflater = crypto::decompressor<compression_format::deflate>::make(std::nullopt);
        ASSERT_TRUE(inflater) << inflater.error();

        const auto message = [&](std::string_view payload) -> std::vector<std::byte> {
            std::vector<std::byte> out;
            auto read = inflater->decompress_chunk(unhex(payload), out);
            if (read) {
                read = inflater->decompress_chunk(unhex("00 00 ff ff"), out);
            }

            return read ? out : bytes_of("<failed>");
        };

        const auto hello = bytes_of("Hello");
        EXPECT_EQ(message("f2 48 cd c9 c9 07 00"), hello);
        EXPECT_EQ(message("f2 00 11 00 00"), hello);
        EXPECT_EQ(message("00 05 00 fa ff 48 65 6c 6c 6f 00"), hello);
        EXPECT_EQ(message("f3 48 cd c9 c9 07 00 00"), hello);
        EXPECT_EQ(message("f2 00 11 00 00"), hello);
        EXPECT_EQ(message("f2 48 05 00 00 00 ff ff ca c9 c9 07 00"), hello);
        EXPECT_EQ(message("00"), std::vector<std::byte>{});
        EXPECT_EQ(message("f2 00 11 00 00"), hello);

        inflater->reset();
        EXPECT_EQ(message("f2 00 11 00 00"), bytes_of("<failed>"));
    }

    TEST(compression_deflate, matches_streams_from_pythons_zlib_in_both_directions) {
        const auto hello = bytes_of("Hello");
        const auto raw = unhex("f3 48 cd c9 c9 07 00");
        const auto zlib = unhex("78 9c f3 48 cd c9 c9 07 00 05 8c 01 f5");
        const auto gzip = unhex("1f 8b 08 00 00 00 00 00 00 ff f3 48 cd c9 c9 07 00 82 89 d1 f7 05 00 00 00");

        EXPECT_EQ(crypto::compress<compression_format::deflate>(hello), raw);
        EXPECT_EQ(crypto::compress<compression_format::zlib>(hello), zlib);
        EXPECT_EQ(crypto::compress<compression_format::gzip>(hello), gzip);

        EXPECT_EQ(crypto::decompress<compression_format::deflate>(raw, std::nullopt), hello);
        EXPECT_EQ(crypto::decompress<compression_format::zlib>(zlib, std::nullopt), hello);
        EXPECT_EQ(crypto::decompress<compression_format::gzip>(gzip, std::nullopt), hello);
    }

    TEST(compression_deflate, a_reference_beyond_the_decompressors_window_fails_across_a_call_boundary) {
        const auto corrupt = std::unexpected(rei::error{crypto::error_code::corrupt_data});
        const auto first = sample(3000);
        const auto second = std::span{first}.first(400);

        auto deflater = crypto::compressor<compression_format::deflate>::make();
        ASSERT_TRUE(deflater) << deflater.error();
        std::vector<std::byte> first_packed;
        std::vector<std::byte> second_packed;
        ASSERT_TRUE(deflater->compress_chunk(first, chunk_mode::flush, first_packed));
        ASSERT_TRUE(deflater->compress_chunk(second, chunk_mode::flush, second_packed));

        for (const auto window_bits : {std::uint8_t{9}, std::uint8_t{15}}) {
            auto inflater =
                crypto::decompressor<compression_format::deflate>::make(std::nullopt, window_bits);
            ASSERT_TRUE(inflater) << inflater.error();

            std::vector<std::byte> out;
            ASSERT_TRUE(inflater->decompress_chunk(first_packed, out));
            EXPECT_EQ(out, first);

            out.clear();
            const auto far = inflater->decompress_chunk(second_packed, out);
            if (window_bits == 9) {
                EXPECT_EQ(far, corrupt);
            } else {
                ASSERT_TRUE(far) << far.error();
                EXPECT_TRUE(std::ranges::equal(out, second));
            }
        }
    }

    TEST(compression_zstd, matches_a_frame_from_pythons_zstd_in_both_directions) {
        const auto hello = bytes_of("Hello");
        const auto frame = unhex("28 b5 2f fd 24 05 29 00 00 48 65 6c 6c 6f 44 7d b2 75");

        EXPECT_EQ(crypto::compress<compression_format::zstd>(hello), frame);
        EXPECT_EQ(crypto::decompress<compression_format::zstd>(frame, std::nullopt), hello);
    }

    TEST(compression_zstd, a_flipped_bit_in_the_packed_text_is_corrupt_data) {
        const auto corrupt = std::unexpected(rei::error{crypto::error_code::corrupt_data});
        auto packed = crypto::compress<compression_format::zstd>(bytes_of("Hello"));
        ASSERT_TRUE(packed) << packed.error();
        ASSERT_EQ(packed->at(9), std::byte{'H'});

        packed->at(9) ^= std::byte{0x01};
        EXPECT_EQ(crypto::decompress<compression_format::zstd>(*packed, std::nullopt), corrupt);
    }

    TEST(compression_brotli, matches_a_stream_from_the_brotli_tool_in_both_directions) {
        const auto hello = bytes_of("Hello");
        const auto stream = unhex("0b 02 80 48 65 6c 6c 6f 03");

        EXPECT_EQ(crypto::compress<compression_format::brotli>(hello, {.level = 5, .window_bits = 22}),
                  stream);
        EXPECT_EQ(crypto::decompress<compression_format::brotli>(stream, std::nullopt), hello);
    }

    TEST(compression_brotli, a_large_window_is_named_in_words) {
        const auto refused = crypto::decompress<compression_format::brotli>(unhex("11 1e"), std::nullopt);
        ASSERT_FALSE(refused);
        EXPECT_EQ(refused.error().detail(), "brotli: a window outside 10 to 24 bits");
    }
} // namespace rei::crypto::tests
