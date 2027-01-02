#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <expected>
#include <format>
#include <fstream>
#include <iterator>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/tests.hpp"
#include "rei/formats/error_code.hpp"
#include "rei/formats/safetensors.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/model.hpp"
#include "rei/ml/shape.hpp"

namespace rei::formats::tests {
    namespace {
        struct refusal {
            std::string what;
            std::vector<std::byte> file;
            formats::error_code code;
            std::string detail;
        };

        auto with_length(std::uint64_t length, std::string_view rest) -> std::vector<std::byte> {
            auto bytes = std::vector<std::byte>(8);
            for (auto index = 0uz; index < bytes.size(); index++) {
                bytes[index] = static_cast<std::byte>(length >> (8 * index));
            }

            bytes.append_range(std::as_bytes(std::span{rest}));
            return bytes;
        }

        auto file(std::string_view header, std::size_t data = 0) -> std::vector<std::byte> {
            auto bytes = with_length(header.size(), header);
            for (auto index = 0uz; index < data; index++) {
                bytes.push_back(static_cast<std::byte>(index));
            }

            return bytes;
        }

        auto tensor_entry(std::string_view name, std::string_view dtype, std::string_view shape,
                          std::uint64_t begin, std::uint64_t end) -> std::string {
            return std::format(R"("{}":{{"dtype":"{}","shape":{},"data_offsets":[{},{}]}})", name, dtype,
                               shape, begin, end);
        }

        auto expect_refused(const std::vector<refusal>& refusals) -> void {
            for (const auto& [what, bytes, code, detail] : refusals) {
                const auto parsed = safetensors::parse(bytes);
                if (parsed) {
                    ADD_FAILURE() << what << " was accepted";
                    continue;
                }

                EXPECT_EQ(parsed.error().code(), code) << what << ": " << parsed.error();
                EXPECT_EQ(parsed.error().detail(), detail) << what;
            }
        }

        auto short_files_and_long_headers(std::string_view name) -> std::vector<refusal> {
            const auto header = std::format("{{{}}}", tensor_entry(name, "U8", "[2]", 0, 2));
            return {
                {
                    .what = "a file of 5 bytes",
                    .file = std::vector<std::byte>(5),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "the file is 5 bytes and a header length takes 8",
                },
                {
                    .what = "an empty header",
                    .file = with_length(0, ""),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "header 1:1",
                },
                {
                    .what = "a length of 100,000,001",
                    .file = with_length(100'000'001, header),
                    .code = formats::error_code::size_exceeded,
                    .detail = "the header is 100000001 bytes and the limit is 100000000",
                },
                {
                    .what = "a length one past the data",
                    .file = with_length(header.size() + 1, header),
                    .code = formats::error_code::invalid_syntax,
                    .detail = std::format("the header is {} bytes and {} follow its length",
                                          header.size() + 1, header.size()),
                },
            };
        }

        auto holes_overlaps_and_trailing_bytes(std::string_view name) -> std::vector<refusal> {
            const auto first = tensor_entry(name, "U8", "[2]", 0, 2);
            return {
                {
                    .what = "a hole",
                    .file =
                        file(std::format("{{{},{}}}", first, tensor_entry("second", "U8", "[2]", 4, 6)), 6),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 1 starts at 4 and tensor 0 ends at 2",
                },
                {
                    .what = "an overlap",
                    .file = file(std::format("{{{},{}}}", tensor_entry(name, "U8", "[4]", 0, 4),
                                             tensor_entry("second", "U8", "[4]", 2, 6)),
                                 6),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 1 starts at 2 and tensor 0 ends at 4",
                },
                {
                    .what = "a first offset of 2",
                    .file = file(std::format("{{{}}}", tensor_entry(name, "U8", "[2]", 2, 4)), 4),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 starts at 2 and the data at 0",
                },
                {
                    .what = "an end before the start",
                    .file =
                        file(std::format("{{{},{}}}", first, tensor_entry("second", "U8", "[0]", 2, 1)), 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 1 ends at 1, before it starts at 2",
                },
                {
                    .what = "one byte after the last tensor",
                    .file = file(std::format("{{{}}}", first), 3),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "the tensors end at 2 and the data at 3",
                },
                {
                    .what = "one byte missing",
                    .file = file(std::format("{{{}}}", first), 1),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "the tensors end at 2 and the data at 1",
                },
                {
                    .what = "a range shorter than its shape",
                    .file = file(std::format("{{{}}}", tensor_entry(name, "F32", "[2]", 0, 4)), 4),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0: 4 bytes do not hold its shape, which takes 8",
                },
            };
        }

        auto repeated_names_and_overflowing_shapes(std::string_view name) -> std::vector<refusal> {
            const auto first = tensor_entry(name, "U8", "[2]", 0, 2);
            return {
                {
                    .what = "a repeated name over one range",
                    .file = file(std::format("{{{},{}}}", first, first), 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 1 has the name of tensor 0",
                },
                {
                    .what = "a repeated metadata key",
                    .file = file(
                        std::format(R"({{"__metadata__":{{"{0}":"1","{0}":"2"}},{1}}})", name, first), 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "metadata entry 1 has the key of metadata entry 0",
                },
                {
                    .what = "two __metadata__ entries",
                    .file = file(std::format(R"({{"__metadata__":{{}},{},"__metadata__":{{}}}})", first), 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "the header has 2 __metadata__ entries",
                },
                {
                    .what = "a repeated dtype field",
                    .file =
                        file(std::format(
                                 R"({{"{}":{{"dtype":"U8","dtype":"U8","shape":[2],"data_offsets":[0,2]}}}})",
                                 name),
                             2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 has 2 dtype fields instead of one",
                },
                {
                    .what = "the shape [0, 18446744073709551615, 2]",
                    .file = file(
                        std::format("{{{}}}", tensor_entry(name, "F32", "[0,18446744073709551615,2]", 0, 0))),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 has a shape whose bits do not fit 64 bits",
                },
                {
                    .what = "the float32 shape [0, 4611686018427387904]",
                    .file = file(
                        std::format("{{{}}}", tensor_entry(name, "F32", "[0,4611686018427387904]", 0, 0))),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 has a shape whose bits do not fit 64 bits",
                },
            };
        }

        auto entries_that_break_the_format(std::string_view name) -> std::vector<refusal> {
            const auto trailing_nul = std::format("{{{}}}", tensor_entry(name, "U8", "[2]", 0, 2));
            const auto overlong = std::format(
                R"({{"{}":{{"dtype":"U8","shape":[2],"data_offsets":[0,2],"x":"{}"}}}})", name, "\xC0\xAF");
            const auto nested =
                std::format(R"({{"{}":{{"dtype":"U8","shape":[2],"data_offsets":[0,2],"x":{}{}}}}})", name,
                            std::string(126, '['), std::string(126, ']'));
            return {
                {
                    .what = "an unknown dtype",
                    .file = file(std::format("{{{}}}", tensor_entry(name, name, "[1]", 0, 1)), 1),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 has a dtype the format does not define",
                },
                {
                    .what = "the dtype f32",
                    .file = file(std::format("{{{}}}", tensor_entry(name, "f32", "[1]", 0, 4)), 4),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 has a dtype the format does not define",
                },
                {
                    .what = "a dtype written as a map",
                    .file = file(
                        std::format(R"({{"{}":{{"dtype":{{"F32":null}},"shape":[1],"data_offsets":[0,4]}}}})",
                                    name),
                        4),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 has a dtype the format does not define",
                },
                {
                    .what = "a negative extent",
                    .file = file(std::format("{{{}}}", tensor_entry(name, "U8", "[-1]", 0, 0))),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0: extent 0 of its shape is not an unsigned integer",
                },
                {
                    .what = "a fractional extent",
                    .file = file(std::format("{{{}}}", tensor_entry(name, "U8", "[2,1.5]", 0, 3)), 3),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0: extent 1 of its shape is not an unsigned integer",
                },
                {
                    .what = "three offsets",
                    .file = file(
                        std::format(R"({{"{}":{{"dtype":"U8","shape":[2],"data_offsets":[0,2,2]}}}})", name),
                        2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 has data_offsets that are not two unsigned integers",
                },
                {
                    .what = "no shape",
                    .file = file(std::format(R"({{"{}":{{"dtype":"U8","data_offsets":[0,2]}}}})", name), 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 has 0 shape fields instead of one",
                },
                {
                    .what = "a tensor entry written as an array",
                    .file = file(std::format(R"({{"{}":["U8",[2],[0,2]]}})", name), 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 is not an object",
                },
                {
                    .what = "a metadata value that is a number",
                    .file = file(std::format(R"({{"__metadata__":{{"{}":1}}}})", name)),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "metadata entry 0 is not a string",
                },
                {
                    .what = "a top-level array",
                    .file = file(std::format(R"(["{}"])", name)),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "the header is not a JSON object",
                },
                {
                    .what = "float4 with the shape [3]",
                    .file = file(std::format("{{{}}}", tensor_entry(name, "F4", "[3]", 0, 2)), 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "tensor 0 takes 12 bits, which is not a whole number of bytes",
                },
                {
                    .what = "a byte order mark",
                    .file = file(std::format("\xEF\xBB\xBF{{{}}}", tensor_entry(name, "U8", "[2]", 0, 2)), 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = "header 1:1",
                },
                {
                    .what = "a NUL after the header",
                    .file = file(trailing_nul + '\0', 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = std::format("header 1:{}", trailing_nul.size() + 1),
                },
                {
                    .what = "an overlong UTF-8 sequence",
                    .file = file(overlong, 2),
                    .code = formats::error_code::invalid_syntax,
                    .detail = std::format("header 1:{}", overlong.find('\xC0') + 1),
                },
                {
                    .what = "128 nested containers",
                    .file = file(nested, 2),
                    .code = formats::error_code::depth_exceeded,
                    .detail = std::format("header 1:{}", nested.find(R"("x":)") + 4 + 126),
                },
            };
        }
    } // namespace

    TEST(safetensors_parse, refuses_short_files_and_headers_past_the_limit_or_the_data) {
        expect_refused(short_files_and_long_headers("weight"));

        const auto header = std::string{"{}"};
        const auto at_limit = safetensors::parse(file(header), {.max_header_size = header.size()});
        EXPECT_TRUE(at_limit) << at_limit.error();

        const auto past_limit = safetensors::parse(file(header), {.max_header_size = header.size() - 1});
        ASSERT_FALSE(past_limit);
        EXPECT_EQ(past_limit.error().code(), formats::error_code::size_exceeded);
        EXPECT_EQ(past_limit.error().detail(), "the header is 2 bytes and the limit is 1");
    }

    TEST(safetensors_parse, refuses_holes_overlaps_and_trailing_bytes) {
        expect_refused(holes_overlaps_and_trailing_bytes("weight"));
    }

    TEST(safetensors_parse, refuses_repeated_names_and_overflowing_shapes) {
        expect_refused(repeated_names_and_overflowing_shapes("weight"));
    }

    TEST(safetensors_parse, refuses_entries_that_break_the_format) {
        expect_refused(entries_that_break_the_format("weight"));
    }

    TEST(safetensors_parse, accepts_what_the_reference_accepts) {
        const auto weight = tensor_entry("weight", "U8", "[2]", 0, 2);
        auto files = std::deque<std::vector<std::byte>>{};
        const auto parse_kept = [&](std::vector<std::byte> bytes) -> std::expected<ml::model, rei::error> {
            return safetensors::parse(files.emplace_back(std::move(bytes)));
        };

        const auto spaced = parse_kept(file(std::format(" \n\t\r{{{}}}\r\n\t ", weight), 2));
        ASSERT_TRUE(spaced) << spaced.error();
        EXPECT_TRUE(spaced->find("weight"));

        const auto unknown = parse_kept(file(
            std::format(
                R"({{"weight":{{"dtype":"U8","shape":[2],"data_offsets":[0,2],"extra":{}{},"extra":"x"}}}})",
                std::string(125, '['), std::string(125, ']')),
            2));
        ASSERT_TRUE(unknown) << unknown.error();
        EXPECT_TRUE(unknown->find("weight"));

        const auto nulled = parse_kept(file(std::format(R"({{"__metadata__":null,{}}})", weight), 2));
        ASSERT_TRUE(nulled) << nulled.error();
        EXPECT_TRUE(nulled->metadata().empty());
        EXPECT_TRUE(nulled->find("weight"));

        const auto shuffled =
            parse_kept(file(std::format("{{{},{}}}", tensor_entry("second", "U8", "[2]", 2, 4), weight), 4));
        ASSERT_TRUE(shuffled) << shuffled.error();
        EXPECT_EQ(shuffled->find("weight")->get().bytes()[0], std::byte{0});
        EXPECT_EQ(shuffled->find("second")->get().bytes()[0], std::byte{2});

        const auto empties =
            parse_kept(file(std::format("{{{},{},{}}}", tensor_entry("rows", "F32", "[0]", 0, 0),
                                        tensor_entry("columns", "U8", "[3,0]", 0, 0),
                                        tensor_entry("last", "U8", "[1]", 0, 1)),
                            1));
        ASSERT_TRUE(empties) << empties.error();
        ASSERT_EQ(empties->entries().size(), 3U);
        EXPECT_TRUE(empties->find("rows")->get().bytes().empty());
        EXPECT_EQ(empties->find("columns")->get().shape(), (ml::shape{3, 0}));

        const auto unnamed = parse_kept(file(std::format("{{{}}}", tensor_entry("", "U8", "[2]", 0, 2)), 2));
        ASSERT_TRUE(unnamed) << unnamed.error();
        EXPECT_TRUE(unnamed->find(""));

        const auto escaped =
            parse_kept(file(std::format("{{{}}}", tensor_entry(R"(a\u0000b)", "U8", "[2]", 0, 2)), 2));
        ASSERT_TRUE(escaped) << escaped.error();
        EXPECT_TRUE(escaped->find(std::string_view{"a\0b", 3}));

        const auto nothing = parse_kept(file("{}"));
        ASSERT_TRUE(nothing) << nothing.error();
        EXPECT_TRUE(nothing->entries().empty());

        const auto packed =
            parse_kept(file(std::format("{{{}}}", tensor_entry("packed", "F4", "[3,2]", 0, 3)), 3));
        ASSERT_TRUE(packed) << packed.error();
        EXPECT_EQ(packed->find("packed")->get().dtype(), ml::dtype::float4);
        EXPECT_EQ(packed->find("packed")->get().bytes().size(), 3U);
    }

    TEST(safetensors_parse, errors_name_a_tensor_by_position_and_never_quote_the_file) {
        constexpr std::string_view marker = "Zq7Mk9";

        auto refusals = short_files_and_long_headers(marker);
        refusals.append_range(holes_overlaps_and_trailing_bytes(marker));
        refusals.append_range(repeated_names_and_overflowing_shapes(marker));
        refusals.append_range(entries_that_break_the_format(marker));
        expect_refused(refusals);

        for (const auto& [what, bytes, code, detail] : refusals) {
            const auto parsed = safetensors::parse(bytes);
            ASSERT_FALSE(parsed) << what;
            EXPECT_FALSE(parsed.error().detail().contains(marker)) << what << ": " << parsed.error().detail();
        }
    }

    TEST(safetensors_parse, every_prefix_of_a_file_is_refused_without_reading_past_it) {
        const auto* const fixture = std::getenv("SAFETENSORS_REFERENCE");
        ASSERT_NE(fixture, nullptr) << "SAFETENSORS_REFERENCE should name the fixture";

        auto stream = std::ifstream{fixture, std::ios::binary};
        const auto text =
            std::string{std::istreambuf_iterator<char>{stream}, std::istreambuf_iterator<char>{}};
        const auto whole = std::as_bytes(std::span{text});
        ASSERT_TRUE(safetensors::parse(whole));

        for (auto length = 0uz; length < whole.size(); length++) {
            const auto copy = whole.first(length) | std::ranges::to<std::vector>();
            ASSERT_EQ(copy.capacity(), length);

            const auto parsed = safetensors::parse(copy);
            EXPECT_FALSE(parsed) << "a prefix of " << length << " bytes was accepted";
        }
    }
} // namespace rei::formats::tests
