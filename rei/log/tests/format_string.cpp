#include <array>
#include <bit>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/log/format_string.hpp"
#include "rei/log/logger.hpp"
#include "rei/log/memory.hpp"
#include "rei/log/print.hpp"
#include "rei/log/record.hpp"

namespace {
    thread_local auto allocations = std::uint64_t{};
} // namespace

auto operator new(std::size_t size) -> void* {
    allocations++;
    if (auto* const made = std::malloc(size)) {
        return made;
    }
    throw std::bad_alloc{};
}

auto operator new(std::size_t size, const std::nothrow_t& /*tag*/) noexcept -> void* {
    allocations++;
    return std::malloc(size);
}

auto operator delete(void* made) noexcept -> void {
    std::free(made);
}

auto operator delete(void* made, const std::nothrow_t& /*tag*/) noexcept -> void {
    std::free(made);
}

auto operator delete(void* made, std::size_t /*size*/) noexcept -> void {
    std::free(made);
}

namespace rei::log::tests {
    namespace {
        struct silent_sink {
            static auto write(const log::record& /*record*/) -> std::expected<void, rei::error> { return {}; }
            static auto flush() -> std::expected<void, rei::error> { return {}; }
        };

        struct point {
            static inline auto formatted = std::uint32_t{};

            std::int32_t left{};
            std::int32_t top{};

            auto operator()() const -> std::int32_t { return left; }
        };

        struct unformattable {};

        struct counts_its_own_arguments {};

        template <typename... Args>
        consteval auto fault_of(std::string_view text) -> std::optional<detail::text_fault> {
            const auto parsed = detail::parse_text<sizeof...(Args)>(text, detail::count_arguments<Args...>());
            return parsed ? std::nullopt : std::optional{parsed.error()};
        }

        template <auto MakeText>
        concept is_accepted = requires { typename std::bool_constant<(MakeText(), true)>; };

        template <typename Front>
        concept goes_before_the_text =
            requires(const log::logger& out, Front& front) { out.info(front, "text"); };

        template <typename Front>
        concept goes_before_the_text_as_a_temporary =
            requires(const log::logger& out) { out.info(Front{}, "text"); };

        template <typename First, typename Second>
        concept go_before_the_text = requires(const log::logger& out, First& first, Second& second) {
            out.info({first, second}, "text");
        };

        template <typename Value>
        concept makes_a_field = requires(Value& value) { log::field("name", value); };
    } // namespace
} // namespace rei::log::tests

template <> struct std::formatter<rei::log::tests::point> : std::formatter<std::string_view> {
    auto format(const rei::log::tests::point& point, std::format_context& context) const
        -> std::format_context::iterator {
        rei::log::tests::point::formatted++;
        return std::formatter<std::string_view>::format(std::format("{}|{}", point.left, point.top), context);
    }
};

template <> struct std::formatter<rei::log::tests::counts_its_own_arguments> {
    std::size_t width{};

    constexpr auto parse(std::format_parse_context& context) -> std::format_parse_context::iterator {
        width = context.next_arg_id();
        return context.begin() + std::string_view{"{}"}.size();
    }

    static auto format(const rei::log::tests::counts_its_own_arguments& /*value*/,
                       std::format_context& context) -> std::format_context::iterator {
        return context.out();
    }
};

namespace rei::log::tests {
    TEST(log_format_string, refuses_what_the_call_cannot_mean) {
        using enum detail::text_fault;
        using field = detail::field_argument<std::int32_t>;
        using number = decltype([] -> std::int32_t { return 1; });
        using nothing = decltype([] -> void {});

        static_assert(fault_of<>("") == std::nullopt);
        static_assert(fault_of<>("{{}} }}{{") == std::nullopt);
        static_assert(fault_of<std::int32_t, std::int32_t>("{} {}") == std::nullopt);
        static_assert(fault_of<std::int32_t, std::string>("{_User1} of {http.status}") == std::nullopt);
        static_assert(fault_of<double, std::int32_t>("{took:.{digits}f}") == std::nullopt);
        static_assert(fault_of<number, field>("{{{}}}") == std::nullopt);

        static_assert(fault_of<std::int32_t>("{} {}") == more_holes_than_arguments);
        static_assert(fault_of<double>("{:.{}f}") == more_holes_than_arguments);
        static_assert(fault_of<std::int32_t, field>("{} {}") == more_holes_than_arguments);
        static_assert(fault_of<std::int32_t, std::int32_t>("{} {{}}") == more_arguments_than_holes);

        static_assert(fault_of<std::int32_t, std::int32_t>("{user} {user:>4}") == repeated_name);
        static_assert(fault_of<double, std::int32_t>("{took:.{took}f}") == repeated_name);
        static_assert(fault_of<std::int32_t>("{0}") == bad_name);
        static_assert(fault_of<double, std::int32_t>("{:.{1}f}") == bad_name);
        static_assert(fault_of<std::int32_t>("{user id}") == bad_name);
        static_assert(fault_of<std::int32_t>("{.user}") == bad_name);

        static_assert(fault_of<std::int32_t, field, std::int32_t>("{} {}") == field_before_argument);
        static_assert(fault_of<unformattable>("{}") == no_formatter);
        static_assert(fault_of<nothing>("{}") == no_formatter);
        static_assert(!makes_a_field<unformattable> && !makes_a_field<field> && makes_a_field<number>);
        static_assert(std::same_as<detail::shown_t<point>, point>);

        static_assert(fault_of<std::int32_t>("{") == open_brace);
        static_assert(fault_of<std::int32_t>("{user took") == open_brace);
        static_assert(fault_of<std::int32_t>("{user:>4") == open_brace);
        static_assert(fault_of<double, std::int32_t>("{:.{digits") == open_brace);
        static_assert(fault_of<double, std::int32_t>("{:.{digits}") == open_brace);
        static_assert(fault_of<std::int32_t>("{}}") == single_closing_brace);
        static_assert(fault_of<>("}") == single_closing_brace);

        static constexpr auto long_text = std::array<char, 65'536>{};
        static_assert(fault_of<>(std::string_view{long_text}) == too_long);

        using counting = counts_its_own_arguments;
        static_assert(is_accepted<[] consteval -> auto {
            return log::format_string<double, std::int32_t>{"{took:.{digits}f}"};
        }>);
        static_assert(!is_accepted<[] consteval -> auto { return log::format_string<double>{"{took:d}"}; }>);
        static_assert(is_accepted<[] consteval -> auto {
            return std::format_string<counting, std::int32_t>{"{:{}}"};
        }>);
        static_assert(!is_accepted<[] consteval -> auto {
            return log::format_string<counting, std::int32_t>{"{:{}}"};
        }>);

        static_assert(goes_before_the_text<log::limit>);
        static_assert(goes_before_the_text_as_a_temporary<log::when_full>);
        static_assert(go_before_the_text<log::limit, log::when_full>);
        static_assert(!goes_before_the_text_as_a_temporary<log::limit>);
        static_assert(!go_before_the_text<log::when_full, log::limit>);
        static_assert(!goes_before_the_text<log::memory>);
        static_assert(!goes_before_the_text<std::string>);
        static_assert(!goes_before_the_text<std::int32_t>);
    }

    TEST(log_format_string, writes_what_std_format_writes) {
        const auto kept = log::memory{};
        const auto out = log::logger{"", {}, kept};
        const auto written = [&kept] -> std::string {
            const auto records = kept.records();
            auto text = records.empty() ? std::string{"no line"} : std::string{records.back().message};
            kept.clear();
            return text;
        };

        auto random = std::mt19937_64{7};
        for (auto i = 0; i < 20'000; i++) {
            const auto bits = std::uint64_t{random()};
            const auto wide = std::bit_cast<double>(bits);
            const auto single = std::bit_cast<float>(static_cast<std::uint32_t>(bits));
            const auto large = static_cast<std::int64_t>(bits);
            const auto usual = static_cast<double>(static_cast<std::int32_t>(bits) % 1'000'000) / 1'000;
            out.info("{} {single} {} {large:>21} {}", wide, single, bits, large, usual);
            ASSERT_EQ(written(), std::format("{} {} {} {:>21} {}", wide, single, bits, large, usual));
        }

        using limits = std::numeric_limits<double>;
        for (const auto number : {
                 0.0,
                 -0.0,
                 0.1,
                 1e15,
                 1e16,
                 100'000.0,
                 123'456'789'012'345'680.0,
                 limits::max(),
                 limits::lowest(),
                 limits::denorm_min(),
                 limits::infinity(),
                 -limits::infinity(),
                 limits::quiet_NaN(),
                 limits::signaling_NaN(),
             }) {
            out.info("{} {:e} {number:>{width}.{digits}f}", number, number, number, 12, 3);
            EXPECT_EQ(written(), std::format("{} {:e} {:>{}.{}f}", number, number, number, 12, 3));
        }

        const auto* const text = "chars";
        const auto* const address = static_cast<const void*>(text);
        out.info("{}{}{}{}{}{}", true, 'x', text, std::string_view{"view"}, address,
                 point{.left = 1, .top = 2});
        EXPECT_EQ(written(),
                  std::format("{}{}{}{}{}{}", true, 'x', text, "view", address, point{.left = 1, .top = 2}));
        out.info("{}{}{}{}{}", std::int16_t{-3}, std::uint8_t{200}, std::int8_t{-5}, 1.5L, std::vector{1, 2});
        EXPECT_EQ(written(), "-3200-51.5[1, 2]");
        out.info("{:?} {:#x} {:5} {:^9} {:d}", "a\"b", 255, true, point{.left = 1, .top = 2}, 'x');
        EXPECT_EQ(written(), std::format("{:?} {:#x} {:5} {:^9} {:d}", "a\"b", 255, true,
                                         point{.left = 1, .top = 2}, 'x'));

        out.info("{{{}}} }}{{ {{{letter}}}", 7, 'c');
        EXPECT_EQ(written(), "{7} }{ {c}");
        out.info("{:2}{:2}{:2}{:2}{:2}{:2}{:2}{:2}{:2}{:2}{:{}}", 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 4);
        EXPECT_EQ(written(), " 0 1 2 3 4 5 6 7 8 9  10");
        out.info(
            "{:%M minutes and %S seconds, in a specification that is a good deal longer than the text of a "
            "usual line, so that no array of a fixed size on the way could hold what it says}",
            std::chrono::seconds{125});
        EXPECT_EQ(written(),
                  "02 minutes and 05 seconds, in a specification that is a good deal longer than the "
                  "text of a usual line, so that no array of a fixed size on the way could hold what it "
                  "says");

        const auto silent = log::logger{"net", {}, silent_sink{}};
        const auto name = std::string(100, 'n');
        const auto before = allocations;
        silent.info("{user:>120} took {took:.2f} of {} ms", name, 1.5, 2.5, log::field("attempt", 3));
        EXPECT_EQ(allocations, before);

        const auto long_text = std::string(5'000, 'a') + std::string(5'000, 'b');
        out.info("{} {long:>10003} {}", long_text, long_text, 1);
        EXPECT_EQ(written(), long_text + "    " + long_text + " 1");
    }

    TEST(log_format_string, named_holes_become_fields_with_their_own_type) {
        const auto kept = log::memory{};
        const auto out = log::logger{"", {}, kept};
        const auto expect_fields = [&kept](const std::vector<log::named_value>& expected) -> void {
            const auto records = kept.records();
            ASSERT_EQ(records.size(), 1);
            const auto fields = records[0].fields;
            ASSERT_EQ(fields.size(), expected.size());
            for (auto i = 0uz; i < fields.size(); i++) {
                EXPECT_EQ(fields[i].name, expected[i].name);
                EXPECT_EQ(fields[i].value, expected[i].value) << expected[i].name;
                EXPECT_EQ(fields[i].in_message, expected[i].in_message) << expected[i].name;
            }
            kept.clear();
        };

        out.info("{flag} {signed} {unsigned} {} {single} {double:.1f} {user:>5} {letter:>3}", true,
                 std::int16_t{-3}, std::uint8_t{4}, 5, 0.1F, 2.25, "ann", 'x', log::field("attempt", 3),
                 log::field("ratio", 0.5L), log::field("initial", 'y'));
        expect_fields({
            {.name = "flag", .value = true, .in_message = true},
            {.name = "signed", .value = std::int64_t{-3}, .in_message = true},
            {.name = "unsigned", .value = std::uint64_t{4}, .in_message = true},
            {.name = "single", .value = 0.1F, .in_message = true},
            {.name = "double", .value = 2.25, .in_message = true},
            {.name = "user", .value = std::string_view{"ann"}, .in_message = true},
            {.name = "letter", .value = std::string_view{"x"}, .in_message = true},
            {.name = "attempt", .value = std::int64_t{3}},
            {.name = "ratio", .value = 0.5},
            {.name = "initial", .value = std::string_view{"y"}},
        });

        const auto long_text = std::string(3'000, 't');
        point::formatted = 0;
        out.info("{long} {place} {list}", long_text, point{.left = 1, .top = 2}, std::vector{1, 2},
                 log::field("other", point{.left = 3, .top = 4}), log::field("lengths", std::array{5, 6}));
        EXPECT_EQ(point::formatted, 2);
        EXPECT_EQ(kept.records().at(0).message, long_text + " 1|2 [1, 2]");
        expect_fields({
            {.name = "long", .value = std::string_view{long_text}, .in_message = true},
            {.name = "place", .value = std::string_view{"1|2"}, .in_message = true},
            {.name = "list", .value = std::string_view{"[1, 2]"}, .in_message = true},
            {.name = "other", .value = std::string_view{"3|4"}},
            {.name = "lengths", .value = std::string_view{"[5, 6]"}},
        });

        const auto code = std::make_error_code(std::errc::connection_refused);
        const auto detail = std::string(40, 'd');
        const auto open = [&] -> rei::error { return rei::error{code, detail}; };
        out.error("{error} {code} {lazy}", open(), code, open, log::field("other", open));
        EXPECT_EQ(kept.records().at(0).message, std::format("{0}: {1} {0} {0}: {1}", code.message(), detail));
        expect_fields({
            {.name = "error", .value = log::error_value{.code = code, .detail = detail}, .in_message = true},
            {.name = "code", .value = log::error_value{.code = code}, .in_message = true},
            {.name = "lazy", .value = log::error_value{.code = code, .detail = detail}, .in_message = true},
            {.name = "other", .value = log::error_value{.code = code, .detail = detail}},
        });

        out.error("cannot open: {:>4}", open());
        EXPECT_EQ(kept.records().at(0).message, std::format("cannot open: {}: {}", code.message(), detail));
        expect_fields({});
    }

    TEST(log_format_string, a_path_is_its_utf8_text) {
        const auto path = std::filesystem::path{u8"\u65E5\u672C \u00E4.txt"};
        const auto text = std::string_view{"\xE6\x97\xA5\xE6\x9C\xAC \xC3\xA4.txt"};
        const auto kept = log::memory{};
        const auto out = log::logger{"", {}, kept};

        out.info("reading {} as {file}", path, path, log::field("other", path));
        log::info(kept, "reading {} as {file}", path, path, log::field("other", path));

        const auto records = kept.records();
        ASSERT_EQ(records.size(), 2);
        for (const auto& record : records) {
            EXPECT_EQ(record.message, std::format("reading {0} as {0}", text));
            ASSERT_EQ(record.fields.size(), 2);
            EXPECT_EQ(record.fields[0].name, "file");
            EXPECT_EQ(record.fields[0].value, log::value{text});
            EXPECT_EQ(record.fields[1].name, "other");
            EXPECT_EQ(record.fields[1].value, log::value{text});
        }
    }
} // namespace rei::log::tests
