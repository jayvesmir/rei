#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <functional>
#include <optional>
#include <ostream>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "rei/core/tests.hpp"
#include "rei/core/error.hpp"
#include "rei/core/url.hpp"

namespace rei::core::tests {
    static_assert(!std::is_default_constructible_v<core::url>); // Has to pass validation
    static_assert(std::is_trivially_copyable_v<core::url_view>); // It's literally just a pile of string views

    template <typename Value>
    auto has_error(const std::expected<Value, rei::error>& result, std::errc expected)
        -> testing::AssertionResult {
        if (result) {
            return testing::AssertionFailure() << "operation succeeded";
        }
        if (result.error().code() != expected) {
            return testing::AssertionFailure() << "unexpected error " << result.error();
        }

        return testing::AssertionSuccess();
    }

    TEST(url, parsing_normalizes_every_component) {
        auto parsed = core::url::make("\t HTTPS://User:Pa ss@EXAM\nPLE.com:443/a/./b/../c d?q=1 2'#fr\tag`\n");
        ASSERT_TRUE(parsed) << parsed.error();

        EXPECT_EQ(parsed->scheme(), "https");
        EXPECT_EQ(parsed->username(), "User");
        EXPECT_EQ(parsed->password(), "Pa%20ss");
        EXPECT_EQ(parsed->host(), "example.com");
        EXPECT_EQ(parsed->port(), std::nullopt);
        EXPECT_EQ(parsed->path(), "/a/c%20d");
        EXPECT_EQ(parsed->query(), "q=1%202%27");
        EXPECT_EQ(parsed->fragment(), "frag%60");
        EXPECT_EQ(parsed->serialize(), "https://User:Pa%20ss@example.com/a/c%20d?q=1%202%27#frag%60");
    }

    TEST(url, hosts_are_parsed_according_to_the_scheme) {
        struct host_case {
            std::string_view input;
            std::optional<std::string_view> host;
            std::string_view href;
        };

        for (const auto& [input, host, href] : {
                 host_case{.input = "http://0x7F.1/", .host = "127.0.0.1", .href = "http://127.0.0.1/"},
                 host_case{
                     .input = "http://M\xC3\xBCnchen.DE/",
                     .host = "xn--mnchen-3ya.de",
                     .href = "http://xn--mnchen-3ya.de/",
                 },
                 // IDNA maps full-width digits to ASCII before the IPv4 check.
                 host_case{
                     .input = "http://\xEF\xBC\x91\xEF\xBC\x92\xEF\xBC\x97.0.0.1/",
                     .host = "127.0.0.1",
                     .href = "http://127.0.0.1/",
                 },
                 // ASCII domains are only lowercased, even with invalid Punycode.
                 host_case{.input = "http://XN--A/", .host = "xn--a", .href = "http://xn--a/"},
                 host_case{
                     .input = "http://[0:0:0:0:0:FFFF:192.168.0.1]/",
                     .host = "[::ffff:c0a8:1]",
                     .href = "http://[::ffff:c0a8:1]/",
                 },
                 host_case{.input = "sc://Ex%41mple/", .host = "Ex%41mple", .href = "sc://Ex%41mple/"},
                 host_case{.input = "file://localhost/x", .host = "", .href = "file:///x"},
                 host_case{.input = "foo://host", .host = "host", .href = "foo://host"},
                 host_case{.input = "mailto:a@b", .host = std::nullopt, .href = "mailto:a@b"},
             }) {
            auto parsed = core::url::make(input);
            ASSERT_TRUE(parsed) << input << ": " << parsed.error();
            EXPECT_EQ(parsed->host(), host) << input;
            EXPECT_EQ(parsed->serialize(), href);
        }
    }

    TEST(url, relative_references_resolve_against_a_base) {
        auto base = core::url::make("https://example.com/a/b/c?x#y");
        ASSERT_TRUE(base) << base.error();

        for (const auto& [input, href] : {
                 std::pair<std::string_view, std::string_view>{"../d", "https://example.com/a/d"},
                 {"?z", "https://example.com/a/b/c?z"},
                 {"//other.org/p", "https://other.org/p"},
                 {"", "https://example.com/a/b/c?x"},
             }) {
            auto resolved = core::url::make(input, *base);
            ASSERT_TRUE(resolved) << input << ": " << resolved.error();
            EXPECT_EQ(resolved->serialize(), href);
        }

        auto opaque = core::url_view::from_serialized("mailto:x");
        ASSERT_TRUE(opaque) << opaque.error();

        auto fragment = core::url::make("#f", *opaque);
        ASSERT_TRUE(fragment) << fragment.error();
        EXPECT_EQ(fragment->serialize(), "mailto:x#f");
        EXPECT_TRUE(tests::has_error(core::url::make("f", *opaque), std::errc::invalid_argument));

        // The Windows drive letter quirk keeps the drive when resolving an absolute path.
        auto drive = core::url::make("file:///C:/dir/file");
        ASSERT_TRUE(drive) << drive.error();

        auto absolute = core::url::make("/x", *drive);
        ASSERT_TRUE(absolute) << absolute.error();
        EXPECT_EQ(absolute->serialize(), "file:///C:/x");
    }

    TEST(url, invalid_input_is_rejected) {
        for (std::string_view input : {
                 "",
                 "example.com",
                 "https://",
                 "https://exa mple.com/",
                 "http://[::1",
                 "http://1.2.3.256/",
                 "http://example.com:65536/",
                 "http://user@/",
                 "\xff",
             }) {
            EXPECT_TRUE(tests::has_error(core::url::make(input), std::errc::invalid_argument)) << input;
        }

        // Once a domain is non-ASCII, IDNA validates its Punycode labels too, while opaque hosts are just
        // percent-encoded.
        EXPECT_TRUE(tests::has_error(core::url::make("http://xn--a.\xC3\x9F/"), std::errc::invalid_argument));

        auto opaque = core::url::make("sc://m\xC3\xBCnchen.de/");
        ASSERT_TRUE(opaque) << opaque.error();
        EXPECT_EQ(opaque->host(), "m%C3%BCnchen.de");
    }

    TEST(url, parts_are_normalized_and_validated) {
        auto built = core::url::make({
            .scheme = "HTTPS",
            .host = "Example.com",
            .port = 443,
            .path = "a b",
            .query = "x y",
            .fragment = "z",
        });
        ASSERT_TRUE(built) << built.error();
        EXPECT_EQ(built->serialize(), "https://example.com/a%20b?x%20y#z");

        // Without a host, a path that doesn't start with "/" is opaque, and "?" can't end it early.
        auto mail = core::url::make({.scheme = "mailto", .path = "me@example.com?subject"});
        ASSERT_TRUE(mail) << mail.error();
        EXPECT_EQ(mail->host(), std::nullopt);
        EXPECT_EQ(mail->serialize(), "mailto:me@example.com%3Fsubject");

        auto rooted = core::url::make({.scheme = "sc", .path = "\t\r\n/a/../b \"c\""});
        ASSERT_TRUE(rooted) << rooted.error();
        EXPECT_EQ(rooted->serialize(), "sc:/b%20%22c%22");

        EXPECT_TRUE(tests::has_error(core::url::make({.scheme = "https"}), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(core::url::make({.scheme = "1x", .host = "a"}), std::errc::invalid_argument));
        EXPECT_TRUE(
            tests::has_error(core::url::make({.scheme = "https", .host = "a/b"}), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(core::url::make({.scheme = "file", .username = "me", .host = ""}),
                              std::errc::invalid_argument));
    }

    TEST(url, writers_normalize_or_leave_the_url_unchanged) {
        auto link = core::url::make("http://example.com:8080/a?q#f");
        ASSERT_TRUE(link) << link.error();

        EXPECT_TRUE(link->scheme("https"));
        EXPECT_TRUE(link->port(443));
        EXPECT_EQ(link->port(), std::nullopt);
        EXPECT_TRUE(link->host("EXAMPLE.org"));
        EXPECT_TRUE(link->username("me"));
        EXPECT_TRUE(link->password("p:w"));
        EXPECT_TRUE(link->path("/x/../y z"));
        EXPECT_TRUE(link->query(std::nullopt));
        EXPECT_TRUE(link->fragment("a b"));
        EXPECT_EQ(link->serialize(), "https://me:p%3Aw@example.org/y%20z#a%20b");

        auto before = link->serialize();
        EXPECT_TRUE(tests::has_error(link->scheme("foo"), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(link->host(""), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(link->host("example.org/path"), std::errc::invalid_argument));
        EXPECT_EQ(link->serialize(), before);

        auto mail = core::url::make("mailto:me@example.com");
        ASSERT_TRUE(mail) << mail.error();
        EXPECT_TRUE(tests::has_error(mail->host("example.com"), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(mail->path("/other"), std::errc::invalid_argument));

        auto file = core::url::make("file:///tmp");
        ASSERT_TRUE(file) << file.error();
        EXPECT_TRUE(tests::has_error(file->port(8080), std::errc::invalid_argument));
        EXPECT_TRUE(tests::has_error(file->username("me"), std::errc::invalid_argument));
    }

    TEST(url, urls_own_their_components_while_views_borrow_them) {
        const std::string text = "https://user@example.com:8443/p?q#f";

        auto owned = core::url::make(text);
        ASSERT_TRUE(owned) << owned.error();

        auto copy = *owned;
        ASSERT_TRUE(copy.path("/other"));
        EXPECT_EQ(owned->path(), "/p");

        core::url_view borrowed = *owned;
        EXPECT_EQ(borrowed.path().data(), owned->path().data());

        auto view = core::url_view::from_serialized(text);
        ASSERT_TRUE(view) << view.error();
        EXPECT_EQ(view->host()->data(), text.data() + text.find("example.com"));
        EXPECT_EQ(view->path().data(), text.data() + text.find("/p"));
        EXPECT_EQ(view->serialize(), text);

        auto shared = *view;
        EXPECT_EQ(shared.path().data(), view->path().data());

        core::url adopted{*view};
        EXPECT_NE(adopted.path().data(), view->path().data());
        EXPECT_EQ(adopted, *owned);

        // Anything the parser would have to rewrite can't be viewed.
        for (std::string_view input :
             {"HTTPS://example.com/", "https://example.com", "https://example.com:443/"}) {
            EXPECT_TRUE(tests::has_error(core::url_view::from_serialized(input), std::errc::invalid_argument))
                << input;
            EXPECT_TRUE(core::url::make(input)) << input;
        }
    }

    TEST(url, prints_itself_and_knows_the_port_of_its_scheme) {
        const auto url = core::url::make("https://example.com/a b");
        ASSERT_TRUE(url) << url.error();
        EXPECT_EQ(std::format("{}", *url), "https://example.com/a%20b");
        EXPECT_EQ(std::format("{:>27}", core::url_view{*url}), "  https://example.com/a%20b");

        const auto port_of = [](std::string_view text) -> std::optional<std::uint16_t> {
            return core::url::make(text).value().effective_port();
        };
        EXPECT_EQ(url->effective_port(), 443);
        EXPECT_EQ(core::url_view{*url}.effective_port(), 443);
        EXPECT_EQ(port_of("ws://example.com:8080"), 8080);
        EXPECT_EQ(port_of("mailto:x"), std::nullopt);
    }

    TEST(url, file_paths_percent_encode_what_the_parser_would_interpret) {
        auto file = core::url::from_path("/tmp/a b/#1%?.txt");
        ASSERT_TRUE(file) << file.error();
        EXPECT_EQ(file->serialize(), "file:///tmp/a%20b/%231%25%3F.txt");

        EXPECT_TRUE(tests::has_error(core::url::from_path("relative/path"), std::errc::invalid_argument));
    }

    TEST(url, file_urls_turn_back_into_the_path_they_name) {
        const std::filesystem::path path{u8"/tmp/a b/#1%?/Grüße.png"};
        auto file = core::url::from_path(path);
        ASSERT_TRUE(file) << file.error();
        EXPECT_EQ(file->to_path(), path);
        EXPECT_EQ(core::url_view{*file}.to_path(), path);

        const auto path_of = [](std::string_view text) -> std::expected<std::filesystem::path, rei::error> {
            return core::url::make(text).and_then(&core::url::to_path);
        };
        EXPECT_EQ(path_of("file://localhost/tmp/my%20photo.png?query#fragment"),
                  std::filesystem::path{"/tmp/my photo.png"});

        for (std::string_view text : {
                 "https://localhost/tmp/photo.png",
                 "file:///tmp/photo.png%00.txt",
                 "file:///tmp/..%2Fphoto.png",
                 "file:///tmp/..%2fphoto.png",
             }) {
            EXPECT_TRUE(tests::has_error(path_of(text), std::errc::invalid_argument)) << text;
        }

#if defined(_WIN32)
        EXPECT_EQ(path_of("file:///C:/my%20photo.png"), std::filesystem::path{"C:\\my photo.png"});
        EXPECT_EQ(path_of("file:///c%3A/photo.png"), std::filesystem::path{"c:\\photo.png"});
        EXPECT_EQ(path_of("file://server/share/photo.png"),
                  std::filesystem::path{"\\\\server\\share\\photo.png"});
        for (std::string_view text : {
                 "file:///C:photo.png",
                 "file:///C:/..%5Cphoto.png",
                 "file:///C:/%FF.png",
             }) {
            EXPECT_TRUE(tests::has_error(path_of(text), std::errc::invalid_argument)) << text;
        }
#else
        EXPECT_EQ(path_of("file:///tmp/%5C%FF.png"), std::filesystem::path{"/tmp/\\\xFF.png"});
        EXPECT_TRUE(tests::has_error(path_of("file://server/share/photo.png"), std::errc::invalid_argument));
#endif
    }

    TEST(url, percent_encoding_covers_delimiters_and_decodes_back) {
        const std::string text = "a b/?&=+%#:@'\xC3\xA9";
        EXPECT_EQ(core::percent_encode(text), "a%20b%2F%3F%26%3D%2B%25%23%3A%40'%C3%A9");
        EXPECT_EQ(core::percent_decode(core::percent_encode(text)), text);
        EXPECT_EQ(core::percent_decode("%4a+%%41%2x%4"), "J+%A%2x%4");

        const auto database = core::url::make("postgres://app:p%40ss%2Fword@db/orders");
        ASSERT_TRUE(database) << database.error();
        EXPECT_EQ(core::percent_decode(database->password()), "p@ss/word");
    }

    TEST(url, params_are_read_as_browsers_read_forms) {
        using params = std::vector<core::url_params::param>;
        for (const auto& [text, expected] : {
                 std::pair<std::string_view, params>{"", {}},
                 {"&a&&b=&=c&", {{"a", ""}, {"b", ""}, {"", "c"}}},
                 {"a==a&a=b+c%2B%20d", {{"a", "=a"}, {"a", "b c+ d"}}},
                 {"%=a&b=%2%2af%2a&c=%2sf%2A", {{"%", "a"}, {"b", "%2*f*"}, {"c", "%2sf*"}}},
                 {"\xEF\xBB\xBFt=%EF%BB%BF&\xE2\x80\xA0", {{"\uFEFFt", "\uFEFF"}, {"\u2020", ""}}},
                 {"%FE%FF=%C2x&\xE2\x82=%ED%A0%80",
                  {{"\uFFFD\uFFFD", "\uFFFDx"}, {"\uFFFD", "\uFFFD\uFFFD\uFFFD"}}},
             }) {
            const auto parsed = core::url_params::parse(text);
            EXPECT_EQ(params(parsed.begin(), parsed.end()), expected) << text;
        }
    }

    TEST(url, params_are_written_into_a_query_and_read_back) {
        core::url_params params{{"page", "1"}, {"q", "\xC3\xA9 & 'b'=~*"}, {"page", "2"}, {"utm", "x"}};
        EXPECT_EQ(params.find("page"), "1");
        EXPECT_EQ(params.find("Page"), std::nullopt);

        params.set("page", "3");
        params.set("size", "10");
        params.add("q", "+");
        params.remove("utm");
        EXPECT_EQ(params, (core::url_params{
                              {"page", "3"},
                              {"q", "\xC3\xA9 & 'b'=~*"},
                              {"size", "10"},
                              {"q", "+"},
                          }));

        const auto text = params.serialize();
        EXPECT_EQ(text, "page=3&q=%C3%A9+%26+%27b%27%3D%7E*&size=10&q=%2B");

        auto link = core::url::make("https://example.com/search?old#top");
        ASSERT_TRUE(link) << link.error();
        ASSERT_TRUE(link->query(text));
        EXPECT_EQ(link->query(), text);
        EXPECT_EQ(core::url_params::parse(*link->query()), params);
    }

    TEST(url, only_urls_with_a_network_host_have_an_origin) {
        const auto origin_of = [](std::string_view text) -> std::optional<std::string> {
            return core::url::make(text).value().origin();
        };
        EXPECT_EQ(origin_of("https://me:secret@Example.com:443/a?b#c"), "https://example.com");
        EXPECT_EQ(origin_of("ws://[::1]:8080/"), "ws://[::1]:8080");
        EXPECT_EQ(origin_of("blob:https://example.com:8443/3f2c"), "https://example.com:8443");
        for (std::string_view text : {"file:///tmp/a", "data:,x", "app://host/", "blob:ftp://host/"}) {
            EXPECT_EQ(origin_of(text), std::nullopt) << text;
        }
    }

    TEST(url, urls_are_keys_of_ordered_and_hashed_sets) {
        std::set<core::url> ordered;
        std::unordered_set<core::url> hashed;
        for (std::string_view text : {
                 "https://b.org/",
                 "https://a.org/2",
                 "HTTPS://A.org:443/x/../1",
                 "https://a.org/1",
                 "https://a.org/1?",
             }) {
            const auto link = core::url::make(text);
            ASSERT_TRUE(link) << link.error();
            ordered.insert(*link);
            hashed.insert(*link);
            EXPECT_EQ(std::hash<core::url>{}(*link), std::hash<core::url_view>{}(*link));
        }

        EXPECT_EQ(hashed.size(), 4u);
        EXPECT_EQ(std::ranges::to<std::vector>(ordered | std::views::transform(&core::url::serialize)),
                  (std::vector<std::string>{
                      "https://a.org/1",
                      "https://a.org/1?",
                      "https://a.org/2",
                      "https://b.org/",
                  }));
    }
} // namespace rei::core::tests
