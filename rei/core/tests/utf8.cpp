#include <cstddef>
#include <string>
#include <string_view>
#include <utility>

#include "gtest/gtest.h"

#include "rei/core/utf8.hpp"

namespace rei::core::tests {
    TEST(utf8, accepts_every_sequence_length_up_to_its_limits) {
        for (std::string_view text : {
                 "",
                 "ascii\x7F",
                 "\xC2\x80", // U+0080
                 "\xDF\xBF", // U+07FF
                 "\xE0\xA0\x80", // U+0800
                 "\xED\x9F\xBF", // U+D7FF, just below the surrogates
                 "\xEE\x80\x80", // U+E000, just above them
                 "\xEF\xBF\xBF", // U+FFFF
                 "\xF0\x90\x80\x80", // U+10000
                 "\xF4\x8F\xBF\xBF", // U+10FFFF
             }) {
            EXPECT_TRUE(core::utf8::is_valid(text)) << testing::PrintToString(text);
        }
    }

    TEST(utf8, rejects_ill_formed_sequences) {
        for (std::string_view text : {
                 "\x80", // continuation without a lead
                 "\xC0\x80", // overlong U+0000
                 "\xE0\x9F\xBF", // overlong U+07FF
                 "\xF0\x8F\xBF\xBF", // overlong U+FFFF
                 "\xED\xA0\x80", // U+D800
                 "\xED\xBF\xBF", // U+DFFF
                 "\xF4\x90\x80\x80", // U+110000
                 "\xF5\x80\x80\x80",
                 "\xFF",
                 "a\xE2\x82", // truncated at the end
                 "\xC3(", // ASCII where a continuation belongs
             }) {
            EXPECT_FALSE(core::utf8::is_valid(text)) << testing::PrintToString(text);
        }
    }

    TEST(utf8, valid_prefix_ends_before_the_first_ill_formed_sequence) {
        for (const auto& [text, prefix] : {
                 std::pair<std::string_view, std::string_view>{"", ""},
                 {"h\xC3\xA9llo", "h\xC3\xA9llo"},
                 {"ab\xFFzz", "ab"},
                 {"a\xE2\x82", "a"},
                 {"ok\xC3(", "ok"},
                 {"\xED\xA0\x80", ""},
                 {"\xE2\x82\xAC\xF4\x90\x80\x80", "\xE2\x82\xAC"},
             }) {
            EXPECT_EQ(core::utf8::valid_prefix(text), prefix) << testing::PrintToString(text);
        }
    }

    TEST(utf8, validator_accepts_valid_text_split_at_every_byte) {
        for (std::string_view text : {
                 "",
                 "ascii\x7F",
                 "\xC2\x80\xDF\xBF",
                 "\xE0\xA0\x80\xED\x9F\xBF\xEE\x80\x80\xEF\xBF\xBF",
                 "\xF0\x90\x80\x80\xF4\x8F\xBF\xBF",
                 "h\xC3\xA9llo \xE2\x82\xAC \xF0\x9F\x98\x80!",
             }) {
            for (auto split = 0uz; split <= text.size(); split++) {
                core::utf8::validator validator;
                EXPECT_TRUE(validator.feed(text.substr(0, split)));
                EXPECT_TRUE(validator.feed(text.substr(split)));
                EXPECT_TRUE(validator.complete()) << testing::PrintToString(text) << " split at " << split;
            }

            core::utf8::validator bytewise;
            for (const auto unit : text) {
                EXPECT_TRUE(bytewise.feed(std::string_view{&unit, 1}));
            }
            EXPECT_TRUE(bytewise.complete());
        }
    }

    TEST(utf8, validator_fails_at_the_first_byte_that_cant_continue_and_stays_failed) {
        for (const auto& [text, first_invalid] : {
                 std::pair<std::string_view, std::size_t>{"\x80", 0},
                 {"\xC0\x80", 0},
                 {"\xE0\x9F\xBF", 1},
                 {"\xF0\x8F\xBF\xBF", 1},
                 {"\xED\xA0\x80", 1},
                 {"\xED\xBF\xBF", 1},
                 {"\xF4\x90\x80\x80", 1},
                 {"\xF5\x80\x80\x80", 0},
                 {"\xFF", 0},
                 {"\xC3(", 1},
                 {"ab\xE2\x82\xACz\xE2(", 7},
             }) {
            core::utf8::validator validator;
            for (auto i = 0uz; i < text.size(); i++) {
                EXPECT_EQ(validator.feed(text.substr(i, 1)), i < first_invalid)
                    << testing::PrintToString(text) << " at " << i;
            }

            EXPECT_FALSE(validator.feed("a"));
            EXPECT_FALSE(validator.complete());
            EXPECT_FALSE(core::utf8::validator{}.feed(text)) << testing::PrintToString(text);
        }
    }

    TEST(utf8, validator_is_incomplete_inside_a_sequence) {
        core::utf8::validator validator;
        EXPECT_TRUE(validator.complete());

        for (std::string_view piece : {"a\xF0", "\x9F", "\x98"}) {
            EXPECT_TRUE(validator.feed(piece));
            EXPECT_FALSE(validator.complete());
        }

        EXPECT_TRUE(validator.feed("\x80"));
        EXPECT_TRUE(validator.complete());
    }

    TEST(utf8, runs_of_ascii_end_where_a_bytewise_check_ends_them) {
        for (const std::string_view tail : {"", "\xC3\xA9", "\xF0\x9D\x84\x9E", "\x80", "\xC3", "\xFF"}) {
            for (auto lead = 0uz; lead < 3; lead++) {
                for (auto run = 0uz; run <= 40; run++) {
                    auto text = std::string(lead, '\xC3');
                    for (auto i = 0uz; i < lead; i++) {
                        text[i] = i % 2 == 0 ? '\xC3' : '\xA9';
                    }
                    text += std::string(run, 'a');
                    text += tail;
                    text += "tail";

                    core::utf8::validator bytewise;
                    auto valid = 0uz;
                    while (valid < text.size() && bytewise.feed(std::string_view{text}.substr(valid, 1))) {
                        valid++;
                    }

                    core::utf8::validator whole;
                    EXPECT_EQ(whole.feed(text), valid == text.size()) << lead << ' ' << run;
                    EXPECT_EQ(whole.complete(), bytewise.complete()) << lead << ' ' << run;
                    EXPECT_EQ(core::utf8::is_valid(text), valid == text.size() && bytewise.complete())
                        << lead << ' ' << run;

                    core::utf8::validator split;
                    EXPECT_EQ(split.feed(std::string_view{text}.substr(0, valid)), true)
                        << lead << ' ' << run;
                    EXPECT_EQ(split.feed(std::string_view{text}.substr(valid)), valid == text.size())
                        << lead << ' ' << run;
                }
            }
        }
    }

    TEST(utf8, valid_prefix_stops_inside_a_long_run_of_ascii) {
        for (auto run = 0uz; run <= 40; run++) {
            const auto text = std::string(run, 'a') + "\xFF" + std::string(20, 'b');
            EXPECT_EQ(core::utf8::valid_prefix(text).size(), run) << run;

            const auto cut = std::string(run, 'a') + "\xE2\x82";
            EXPECT_EQ(core::utf8::valid_prefix(cut).size(), run) << run;
        }
    }

    TEST(utf8, append_encodes_scalar_values_only) {
        for (const auto& [code_point, encoded] : {
                 std::pair<char32_t, std::string_view>{U'A', "A"},
                 {U'\u007F', "\x7F"},
                 {U'\u0080', "\xC2\x80"},
                 {U'\u07FF', "\xDF\xBF"},
                 {U'\u0800', "\xE0\xA0\x80"},
                 {U'\u20AC', "\xE2\x82\xAC"},
                 {U'\uFFFF', "\xEF\xBF\xBF"},
                 {U'\U00010000', "\xF0\x90\x80\x80"},
                 {U'\U0010FFFF', "\xF4\x8F\xBF\xBF"},
             }) {
            std::string out{"<"};
            EXPECT_TRUE(core::utf8::append(out, code_point));
            EXPECT_EQ(out.substr(1), encoded);
            EXPECT_TRUE(core::utf8::is_valid(out));
        }

        for (const auto code_point : {char32_t{0xD800}, char32_t{0xDFFF}, char32_t{0x110000}}) {
            std::string out{"<"};
            EXPECT_FALSE(core::utf8::append(out, code_point));
            EXPECT_EQ(out, "<");
        }
    }
} // namespace rei::core::tests
