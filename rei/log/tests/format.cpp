#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <limits>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "gtest/gtest.h"

#include "rei/log/detail/text.hpp"
#include "rei/log/error_code.hpp"
#include "rei/log/format.hpp"
#include "rei/log/record.hpp"

namespace app {
    auto run() -> std::source_location;
} // namespace app

namespace rei::log::tests {
    using namespace std::chrono_literals;
    using namespace std::string_literals;
    using namespace std::string_view_literals;

    namespace {
        constexpr auto agreed_time =
            std::chrono::sys_days{std::chrono::December / 22 / 2026} + 12h + 4min + 31s + 208'123us;

        static_assert(log::format<log::text> && log::format<log::json> && log::format<log::pattern>);
        static_assert(log::format<log::any_format> && !log::format<log::record>);
    } // namespace

    TEST(log_text, writes_the_agreed_lines) {
        const auto line = [](log::record record, bool color = false) -> std::string {
            record.time = agreed_time;
            auto out = "kept|"s;
            detail::render(log::text{}, record, color, out);
            return out;
        };
        const auto place = app::run();
        const auto in_message = std::array{
            log::named_value{.name = "user", .value = "ann"sv, .in_message = true},
            log::named_value{.name = "took", .value = 1.23456, .in_message = true},
        };
        const auto after_message = std::array{
            log::named_value{.name = "attempt", .value = std::int64_t{3}},
            log::named_value{.name = "path", .value = "/a b"sv},
            log::named_value{.name = "empty", .value = ""sv},
            log::named_value{.name = "query", .value = "a=\"b\""sv},
        };
        const auto failure = log::error_value{
            .code = log::error_code::export_refused,
            .detail = "10.0.0.1:80",
        };
        const auto errors = std::array{
            log::named_value{.name = "error", .value = failure},
            log::named_value{.name = "code", .value = log::error_value{.code = failure.code}},
        };

        EXPECT_EQ(line({.message = "took 3 ms", .location = place}),
                  "kept|2026-12-22 13:04:31.208 info     took 3 ms (main.cpp:33)");
        EXPECT_EQ(line({
                      .logger = "net",
                      .message = "user ann took 1.23 ms",
                      .fields = in_message,
                      .location = place,
                  }),
                  "kept|2026-12-22 13:04:31.208 info     net: user ann took 1.23 ms (main.cpp:33)");
        EXPECT_EQ(line({
                      .level = log::level::warning,
                      .logger = "net",
                      .message = "retrying db",
                      .fields = after_message,
                      .location = place,
                  }),
                  "kept|2026-12-22 13:04:31.208 warning  net: retrying db attempt=3 path=\"/a b\" empty=\"\" "
                  "query=\"a=\\\"b\\\"\" (main.cpp:33)");
        EXPECT_EQ(line({
                      .level = log::level::error,
                      .logger = "net",
                      .message = "cannot connect",
                      .fields = errors,
                      .location = place,
                  }),
                  "kept|2026-12-22 13:04:31.208 error    net: cannot connect "
                  "error=\"export refused: 10.0.0.1:80\" code=\"export refused\" (main.cpp:33)");
        EXPECT_EQ(line({.level = log::level::critical, .logger = "vulkan", .message = "device lost"}, true),
                  "kept|2026-12-22 13:04:31.208 \x1b[1;31mcritical\x1b[0m vulkan: device lost");

        const auto own = log::any_format{
            [](const log::record& record) -> std::string { return "mine: " + std::string{record.message}; },
        };
        auto out = "kept|"s;
        detail::render(own, {.message = "one\n"}, true, out);
        EXPECT_EQ(out, "kept|mine: one\n");
    }

    TEST(log_text, escapes_what_could_pass_for_a_line_or_a_command) {
        const auto line = [](std::string_view logger, std::string_view message,
                             std::span<const log::named_value> fields = {}) -> std::string {
            const auto whole = log::text{}({
                .time = agreed_time,
                .logger = logger,
                .message = message,
                .fields = fields,
            });
            return whole.substr("2026-12-22 13:04:31.208 info     "sv.size());
        };

        EXPECT_EQ(line("net", "first\nsecond \x1b[31mred\x1b[0m"),
                  "net: first\n    second \\x1b[31mred\\x1b[0m");
        EXPECT_EQ(line("a\nb", "one\r\ntwo\rthree\tfour\n"), "a\n    b: one\r\n    two\\rthree\tfour\n    ");
        EXPECT_EQ(line("net", "\0|\x7F|\xC2\x85|\xC2\x9B|\xFF|\xE2\x82|\xED\xA0\x80"sv),
                  "net: \\x00|\\x7f|\\u0085|\\u009b|\\xff|\\xe2\\x82|\\xed\\xa0\\x80");
        EXPECT_EQ(line("net", "caf\xC3\xA9 \xC2\xA3 \xE2\x82\xAC \xF0\x9F\x99\x82 \"\\"),
                  "net: caf\xC3\xA9 \xC2\xA3 \xE2\x82\xAC \xF0\x9F\x99\x82 \"\\");

        const auto fields = std::array{
            log::named_value{.name = "lines", .value = "one\r\ntwo"sv},
            log::named_value{.name = "tab", .value = "\t"sv},
            log::named_value{.name = "path", .value = "C:\\new"sv},
            log::named_value{.name = "pair", .value = "a=b"sv},
            log::named_value{.name = "bytes", .value = "\x1b\xC2\x9B\xFF"sv},
            log::named_value{.name = "plain", .value = "caf\xC3\xA9,(x)"sv},
            log::named_value{.name = "two words\n", .value = true},
            log::named_value{.name = "", .value = std::numeric_limits<std::int64_t>::min()},
            log::named_value{.name = "high", .value = std::numeric_limits<std::uint64_t>::max()},
            log::named_value{.name = "single", .value = 0.1F},
            log::named_value{.name = "double", .value = 1e300},
            log::named_value{.name = "down", .value = -std::numeric_limits<float>::infinity()},
            log::named_value{.name = "nan", .value = std::numeric_limits<double>::signaling_NaN()},
        };
        EXPECT_EQ(line("net", "", fields),
                  "net:  lines=\"one\\r\\ntwo\" tab=\"\\t\" path=\"C:\\\\new\" pair=\"a=b\" "
                  "bytes=\"\\x1b\\u009b\\xff\" "
                  "plain=caf\xC3\xA9,(x) \"two words\\n\"=true \"\"=-9223372036854775808 "
                  "high=18446744073709551615 single=0.1 double=1e+300 down=-inf nan=nan");
    }

    TEST(log_json, writes_the_agreed_line) {
        const auto failure = log::error_value{
            .code = log::error_code::export_refused,
            .detail = "10.0.0.1:80",
        };
        const auto fields = std::array{
            log::named_value{.name = "attempt", .value = std::int64_t{3}, .in_message = true},
            log::named_value{.name = "error", .value = failure},
        };
        EXPECT_EQ(log::json{}({
                      .time = agreed_time,
                      .level = log::level::error,
                      .logger = "net",
                      .message = "cannot connect",
                      .fields = fields,
                      .location = app::run(),
                      .thread = 8213,
                  }),
                  R"({"time":"2026-12-22T12:04:31.208123Z","level":"error","logger":"net",)"
                  R"("message":"cannot connect","fields":{"attempt":3,"error":{"type":"rei.log:4",)"
                  R"("message":"export refused","detail":"10.0.0.1:80"}},"file":"src/main.cpp","line":33,)"
                  R"("function":"app::run","thread":8213})");
        EXPECT_EQ(log::any_format{log::json{}}({.time = agreed_time, .thread = 0}),
                  R"({"time":"2026-12-22T12:04:31.208123Z","level":"info","message":"","thread":0})");

        const auto values = std::array{
            log::named_value{.name = "nan", .value = std::numeric_limits<double>::quiet_NaN()},
            log::named_value{.name = "up", .value = std::numeric_limits<float>::infinity()},
            log::named_value{.name = "down", .value = -std::numeric_limits<double>::infinity()},
            log::named_value{.name = "single", .value = 0.1F},
            log::named_value{.name = "high", .value = std::numeric_limits<std::uint64_t>::max()},
            log::named_value{.name = "flag", .value = false},
            log::named_value{.name = "code", .value = log::error_value{.code = failure.code}},
            log::named_value{.name = "a\"b", .value = "\\ \n\r\t\0\x1b\x7F"sv},
            log::named_value{.name = "bytes", .value = "\xC3\xA9 \xC2\x9B \xFF \xE2\x82"sv},
        };
        const auto line = log::json{}({.message = "\"\n", .fields = values, .thread = 1});
        EXPECT_EQ(line.substr(line.find(R"("message")")),
                  R"("message":"\"\n","fields":{"nan":"NaN","up":"Infinity","down":"-Infinity","single":0.1,)"
                  R"("high":18446744073709551615,"flag":false,)"
                  R"("code":{"type":"rei.log:4","message":"export refused"},)"
                  R"("a\"b":"\\ \n\r\t\u0000\u001b\u007f",)"
                  "\"bytes\":\"\xC3\xA9 \\u009b \xEF\xBF\xBD \xEF\xBF\xBD\xEF\xBF\xBD\"},\"thread\":1}");
    }

    TEST(log_json, names_a_function_without_its_return_type_and_parameters) {
        constexpr auto spellings = std::to_array<std::pair<std::string_view, std::string_view>>({
            {"std::source_location app::free(int, const char *)", "app::free"},
            {
                "std::source_location app::(anonymous namespace)::widget::draw(T, "
                "std::function<void (int)>) const [T = double]",
                "app::(anonymous namespace)::widget::draw",
            },
            {
                "std::source_location app::(anonymous namespace)::widget::operator()(int) const",
                "app::(anonymous namespace)::widget::operator()",
            },
            {
                "bool app::(anonymous namespace)::widget::operator bool() const",
                "app::(anonymous namespace)::widget::operator bool",
            },
            {
                "auto main()::(anonymous class)::operator()(int) const",
                "main()::(anonymous class)::operator()",
            },
            {"auto main()::(lambda)::operator()(int) const", "main()::(lambda)::operator()"},
            {"int main()", "main"},
            {"std::source_location app::free(int, const char*)", "app::free"},
            {
                "std::source_location app::{anonymous}::widget::draw(T, std::function<void(int)>) const "
                "[with T = double]",
                "app::{anonymous}::widget::draw",
            },
            {
                "std::source_location app::{anonymous}::widget::operator()(int) const",
                "app::{anonymous}::widget::operator()",
            },
            {"app::{anonymous}::widget::operator bool() const", "app::{anonymous}::widget::operator bool"},
            {"main()::<lambda(int)>", "main()::<lambda(int)>"},
            {"struct std::source_location __cdecl app::free(int,const char *)", "app::free"},
            {
                "struct std::source_location __cdecl app::`anonymous-namespace'::widget::draw<double>"
                "(double,class std::function<void __cdecl(int)>) const",
                "app::`anonymous-namespace'::widget::draw<double>",
            },
            {
                "struct std::source_location __cdecl app::`anonymous-namespace'::widget::"
                "operator ()(int) const",
                "app::`anonymous-namespace'::widget::operator ()",
            },
            {
                "__cdecl app::`anonymous-namespace'::widget::operator bool(void) const",
                "app::`anonymous-namespace'::widget::operator bool",
            },
            {
                "struct std::source_location __cdecl main::<lambda_1>::operator ()(int) const",
                "main::<lambda_1>::operator ()",
            },
            {"int __cdecl main(void)", "main"},

            {"const char *app::pointer(const std::vector<int> &)", "app::pointer"},
            {
                "static void *app::box<char>::operator new[](std::size_t) [T = char]",
                "app::box<char>::operator new[]",
            },
            {"const T* app::box<T>::operator->() const [with T = int]", "app::box<T>::operator->"},
            {
                "bool __cdecl app::operator <<double>(const struct app::plain &,double)",
                "app::operator <<double>",
            },
            {"app::box<T>::operator const char*() const [with T = int]", "app::box<T>::operator const char*"},
            {
                "app::box<T>::operator std::function<void(int)>() const [with T = int]",
                "app::box<T>::operator std::function<void(int)>",
            },
            {
                "auto app::takes(std::function<auto (int) -> void>)::(lambda)::operator()() const",
                "app::takes(std::function<auto (int) -> void>)::(lambda)::operator()",
            },
            {
                "app::widget::run(int) const &::<lambda(auto:6)> [with auto:6 = double]",
                "app::widget::run(int) const &::<lambda(auto:6)>",
            },
            {"decltype(auto) app::deduced(int)", "app::deduced"},
            {"(lambda at main.cpp:12:38) app::make()", "app::make"},
            {"void app::late(T) requires  sizeof (T) > 2 && (small<T>) [with T = int]", "app::late"},
            {"void (*app::callback(int))(double)", "void (*app::callback(int))(double)"},
            {"", ""},
        });
        for (const auto& [signature, name] : spellings) {
            EXPECT_EQ(detail::function_name(signature), name);
        }
    }

    TEST(log_clock, agrees_with_the_c_library_across_a_day_and_an_offset) {
        const auto layout = log::pattern{"{date} {time} {offset}"};
        const auto new_year = std::chrono::sys_days{std::chrono::January / 1 / 2026};
        auto last = std::string{"+01:00"};
        auto changes = 0uz;

        for (auto passed = 30min; passed < std::chrono::days{365}; passed += 30min) {
            const auto change = std::chrono::sys_seconds{new_year + passed};
            for (const auto time : {change, change - 1s, change, change + 1s}) {
                const auto second = std::chrono::system_clock::to_time_t(time);
                const auto fields = *std::localtime(&second);
                auto text = std::array<char, 32>{};
                std::strftime(text.data(), text.size(), "%Y-%m-%d %H:%M:%S %z", &fields);
                auto expected = std::string{text.data()};
                expected.insert(expected.size() - 2, ":");
                ASSERT_EQ(layout({.time = time}), expected);

                const auto offset = expected.substr(expected.size() - last.size());
                changes += offset != last ? 1 : 0;
                last = offset;
            }
        }
        EXPECT_EQ(changes, 6);

        const auto timestamp = [](std::chrono::system_clock::time_point time,
                                  std::optional<std::uint8_t> digits) -> std::string {
            auto out = std::string{};
            detail::append_timestamp(out, time, digits);
            return out;
        };
        EXPECT_EQ(timestamp(agreed_time, std::nullopt), "2026-12-22T12:04:31Z");
        EXPECT_EQ(timestamp(agreed_time, 9), "2026-12-22T12:04:31.208123000Z");
        EXPECT_EQ(timestamp(new_year - 1us, 3), "2025-12-31T23:59:59.999Z");
        EXPECT_EQ(timestamp(std::chrono::sys_days{} - 1us, 6), "1969-12-31T23:59:59.999999Z");
        EXPECT_EQ(timestamp(std::chrono::sys_days{} - 90s, std::nullopt), "1969-12-31T23:58:30Z");
        EXPECT_EQ(timestamp(std::chrono::sys_days{} + 30s, std::nullopt), "1970-01-01T00:00:30Z");
    }
} // namespace rei::log::tests

namespace app {
    auto run() -> std::source_location {
#line 33 "src/main.cpp"
        return std::source_location::current();
    }
} // namespace app
