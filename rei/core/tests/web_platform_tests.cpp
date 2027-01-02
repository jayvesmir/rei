#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/core/tests.hpp"
#include "rei/core/url.hpp"
#include "rei/formats/json.hpp"

namespace rei::core::tests {
    namespace {
        namespace json = rei::formats::json;

        auto load(const char* variable) -> std::expected<json::value, rei::error> {
            const char* path = std::getenv(variable);
            std::ifstream file{path == nullptr ? "" : path, std::ios::binary};
            return json::parse(
                std::string{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}});
        }

        auto text_of(const json::value& entry, std::string_view key) -> std::optional<std::string_view> {
            return entry.find(key).and_then(&json::value::as_string);
        }

        auto expect_attributes(const core::url_view& link, const json::value& expected) -> void {
            const auto host = std::string{link.host().value_or("")};
            const auto port = link.port() ? std::to_string(*link.port()) : std::string{};
            const auto query = link.query().value_or("");
            const auto fragment = link.fragment().value_or("");

            const std::map<std::string_view, std::string> attributes{
                {"href", link.serialize()},
                {"origin", link.origin().value_or("null")},
                {"protocol", std::format("{}:", link.scheme())},
                {"username", std::string{link.username()}},
                {"password", std::string{link.password()}},
                {"host", port.empty() ? host : std::format("{}:{}", host, port)},
                {"hostname", host},
                {"port", port},
                {"pathname", std::string{link.path()}},
                {"search", query.empty() ? std::string{} : std::format("?{}", query)},
                {"hash", fragment.empty() ? std::string{} : std::format("#{}", fragment)},
            };

            for (const auto& [name, actual] : attributes) {
                if (const auto text = tests::text_of(expected, name)) {
                    EXPECT_EQ(actual, *text) << name;
                }
            }
        }

        auto write_attribute(core::url& link, std::string_view name, std::string_view value)
            -> std::expected<void, rei::error> {
            if (name == "protocol") {
                return link.scheme(value.substr(0, value.find(':')));
            }
            if (name == "username") {
                return link.username(value);
            }
            if (name == "password") {
                return link.password(value);
            }
            if (name == "hostname") {
                return link.host(value);
            }
            if (name == "pathname") {
                return link.path(value);
            }
            if (name == "search") {
                return link.query(value.empty()
                                      ? std::nullopt
                                      : std::optional{value.substr(value.starts_with('?') ? 1 : 0)});
            }
            if (name == "hash") {
                return link.fragment(value.empty()
                                         ? std::nullopt
                                         : std::optional{value.substr(value.starts_with('#') ? 1 : 0)});
            }
            if (name == "port" && value.empty()) {
                return link.port(std::nullopt);
            }

            std::uint16_t port{};
            const auto is_number =
                std::from_chars(value.data(), value.data() + value.size(), port).ec == std::errc{};
            if (name != "port" || !is_number) {
                return std::unexpected(rei::error{core::make_error_code(core::error_code::invalid_argument),
                                                  "no writer takes this value"});
            }

            return link.port(port);
        }
    } // namespace

    TEST(web_platform_tests, urls_are_parsed_as_browsers_do) {
        const auto document = tests::load("WPT_URLTESTDATA");
        ASSERT_TRUE(document) << "WPT_URLTESTDATA should point to urltestdata.json: " << document.error();

        const auto entries = document->as_array().value();
        auto cases = 0;
        for (const auto& entry : entries) {
            const auto input = tests::text_of(entry, "input");
            if (!input) {
                continue;
            }

            cases++;
            const auto base = tests::text_of(entry, "base");
            SCOPED_TRACE(testing::PrintToString(*input) + " with the base " + testing::PrintToString(base));

            const auto parsed = base
                                    ? core::url::make(*base).and_then(
                                          [&](const core::url& link) -> std::expected<core::url, rei::error> {
                                              return core::url::make(*input, link);
                                          })
                                    : core::url::make(*input);
            const auto href = parsed ? std::optional{parsed->serialize()} : std::nullopt;
            EXPECT_EQ(href, tests::text_of(entry, "href"));
            if (!href) {
                continue;
            }

            tests::expect_attributes(*parsed, entry);
            const auto view = core::url_view::from_serialized(*href);
            EXPECT_TRUE(view && *view == core::url_view{*parsed}) << *href << " reads back as another URL";
        }

        EXPECT_EQ(cases, 987);
    }

    TEST(web_platform_tests, hosts_become_ascii_as_browsers_do) {
        const auto document = tests::load("WPT_TOASCII");
        ASSERT_TRUE(document) << "WPT_TOASCII should point to toascii.json: " << document.error();

        const auto entries = document->as_array().value();
        auto cases = 0;
        for (const auto& entry : entries) {
            const auto input = tests::text_of(entry, "input");
            if (!input) {
                continue;
            }

            cases++;
            SCOPED_TRACE(testing::PrintToString(*input));

            const auto output = tests::text_of(entry, "output");
            const auto parsed = core::url::make(std::format("https://{}/x", *input));
            EXPECT_EQ(parsed ? std::optional{parsed->serialize()} : std::nullopt,
                      output.transform([](std::string_view host) -> std::string {
                          return std::format("https://{}/x", host);
                      }));

            auto link = core::url::make("https://x/x");
            ASSERT_TRUE(link) << link.error();
            EXPECT_EQ(link->host(*input).has_value(), output.has_value());
            EXPECT_EQ(link->host(), output.value_or("x"));
        }

        EXPECT_EQ(cases, 87);
    }

    TEST(web_platform_tests, writers_change_urls_as_browsers_do) {
        const std::set<std::tuple<std::string_view, std::string_view, std::string_view>> refused_only_by_rei{
            {"protocol", "http://test/", "h\r\ntt\tps"},
            {"protocol", "http://test/", "https\r"},
            {"hostname", "sc://x/", "#"},
            {"hostname", "sc://x/", "/"},
            {"hostname", "sc://x/", "?"},
            {"hostname", "http://example.net/path", "example.com/stuff"},
            {"hostname", "http://example.net/path", "example.com?stuff"},
            {"hostname", "http://example.net/path", "example.com#stuff"},
            {"hostname", "http://example.net/path", "example.com\\stuff"},
            {"hostname", "sc://example.com/", "///bad.com"},
            {"hostname", "https://test.invalid/", "test/@aaa"},
            {"hostname", "https://test.invalid/", "test/:aaa"},
            {"port", "https://domain.com:443", "\t8080"},
            {"port", "wpt++://domain.com:443", "\t8080"},
            {"port", "https://domain.com:3000", "\n\t80\n\t80\n\t"},
        };

        const auto document = tests::load("WPT_SETTERS_TESTS");
        ASSERT_TRUE(document) << "WPT_SETTERS_TESTS should point to setters_tests.json: " << document.error();

        const auto setters = document->as_object().value();
        auto cases = 0;
        auto refusals = 0uz;
        for (const auto& [name, entries] : setters.get()) {
            if (name == "comment" || name == "host" || name == "href") {
                continue;
            }

            const auto held = entries.as_array().value();
            for (const auto& entry : held) {
                const auto href = tests::text_of(entry, "href");
                const auto value = tests::text_of(entry, "new_value");
                const auto expected = entry.find("expected");
                ASSERT_TRUE(href && value && expected) << name;

                cases++;
                SCOPED_TRACE(std::format("{} = {} on {}", name, testing::PrintToString(*value), *href));

                auto link = core::url::make(*href);
                ASSERT_TRUE(link) << link.error();

                const auto before = link->serialize();
                const auto written = tests::write_attribute(*link, name, *value);
                if (refused_only_by_rei.contains({name, *href, *value})) {
                    refusals++;
                    EXPECT_FALSE(written);
                    EXPECT_EQ(link->serialize(), before);
                } else {
                    tests::expect_attributes(*link, *expected);
                }
            }
        }

        EXPECT_EQ(cases, 213);
        EXPECT_EQ(refusals, refused_only_by_rei.size());
    }
} // namespace rei::core::tests
