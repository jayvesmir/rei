#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <expected>
#include <format>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <set>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <csignal>
#include <ctime>

#include <pthread.h>
#endif

#include "gtest/gtest.h"

#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/core/version.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/formats/json.hpp"
#include "rei/log/error_code.hpp"
#include "rei/log/otlp.hpp"
#include "rei/log/record.hpp"
#include "rei/log/sink.hpp"
#include "rei/log/tests/otlp_decode.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/server.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/transport.hpp"

namespace app {
    static auto run() -> std::source_location {
        return std::source_location::current();
    }
} // namespace app

namespace rei::log::tests {
    using namespace std::chrono_literals;
    using namespace std::string_view_literals;

    namespace {
        static_assert(log::sink<log::otlp>);

        constexpr auto longest_wait = std::chrono::seconds{10};
        constexpr auto never = std::chrono::hours{1};
        constexpr auto encodings = std::array{log::otlp_encoding::protobuf, log::otlp_encoding::json};

        struct received_request {
            std::uint16_t port{};
            std::string path;
            net::http::headers headers;
            std::string body;
        };

        class collector {
          private:
            std::function<auto()->void> m_before_answer;
            std::mutex m_mutex;
            std::condition_variable m_received;
            std::vector<received_request> m_requests;
            std::deque<net::http::response> m_answers;
            net::http::response m_usual_answer;
            net::http::server m_server;
            std::uint16_t m_port;
            std::jthread m_thread;

            auto _receive(net::http::request& request) -> std::expected<net::http::response, rei::error> {
                const auto body = request.text();
                if (!body) {
                    return std::unexpected(body.error());
                }

                auto received = received_request{
                    .port = request.peer().port,
                    .path = std::string{request.path()},
                    .headers = {},
                    .body = std::string{*body},
                };
                for (const auto& [name, value] : request.head().headers) {
                    received.headers.add(name, value);
                }
                {
                    const auto lock = std::scoped_lock{m_mutex};
                    m_requests.push_back(std::move(received));
                }
                m_received.notify_all();
                if (m_before_answer) {
                    m_before_answer();
                }

                const auto lock = std::scoped_lock{m_mutex};
                if (m_answers.empty()) {
                    return m_usual_answer;
                }

                auto answer = std::move(m_answers.front());
                m_answers.pop_front();
                return answer;
            }

          public:
            explicit collector(std::function<auto()->void> before_answer = {})
                : m_before_answer(std::move(before_answer)),
                  m_server(
                      [this](net::http::request& request) -> std::expected<net::http::response, rei::error> {
                          return _receive(request);
                      }),
                  m_port(m_server.listen({.address = "127.0.0.1", .port = 0}).value().port),
                  m_thread([this] -> void { (void)m_server.run(); }) {}

            collector(const collector&) = delete;
            auto operator=(const collector&) -> collector& = delete;

            ~collector() { m_server.stop(); }

            [[nodiscard]] auto url(std::string_view path = "/v1/logs") const -> std::string {
                return std::format("http://127.0.0.1:{}{}", m_port, path);
            }

            auto answer(std::vector<net::http::response> next, net::http::response usual = {}) -> void {
                const auto lock = std::scoped_lock{m_mutex};
                m_answers.assign(next.begin(), next.end());
                m_usual_answer = std::move(usual);
            }

            auto take(std::size_t count) -> std::vector<received_request> {
                auto lock = std::unique_lock{m_mutex};
                m_received.wait_for(lock, longest_wait, [&] -> bool { return m_requests.size() >= count; });
                return std::exchange(m_requests, {});
            }
        };

        class error_list {
          private:
            std::mutex m_mutex;
            std::vector<rei::error> m_errors;

          public:
            auto handler() -> std::function<auto(const rei::error&)->void> {
                return [this](const rei::error& error) -> void {
                    const auto lock = std::scoped_lock{m_mutex};
                    m_errors.push_back(error);
                };
            }

            auto take() -> std::vector<rei::error> {
                const auto lock = std::scoped_lock{m_mutex};
                return std::exchange(m_errors, {});
            }
        };

        class environment {
          private:
            std::vector<std::string> m_names;

            static auto _write(const std::string& name, const std::string& text) -> void {
#if defined(_WIN32)
                _putenv_s(name.c_str(), text.c_str());
#else
                setenv(name.c_str(), text.c_str(), 1);
#endif
            }

          public:
            environment() = default;
            environment(const environment&) = delete;
            auto operator=(const environment&) -> environment& = delete;

            ~environment() {
                for (const auto& name : m_names) {
                    _write(name, "");
                }
            }

            auto set(const std::string& name, const std::string& text) -> void {
                m_names.push_back(name);
                _write(name, text);
            }
        };

        auto content_of(const received_request& request) -> formats::json::value {
            auto text = request.body;
            if (request.headers.find("Content-Encoding") == "gzip") {
                const auto unpacked = crypto::decompress<crypto::compression_format::gzip>(
                    std::as_bytes(std::span{request.body}), std::nullopt);
                EXPECT_TRUE(unpacked) << "a body that is no gzip";
                text = net::http::body{unpacked.value_or(std::vector<std::byte>{})}.text();
            }
            if (request.headers.find("Content-Type") == "application/x-protobuf") {
                return read_protobuf("ExportLogsServiceRequest", text);
            }

            EXPECT_EQ(request.headers.find("Content-Type"), "application/json");
            return read_json("ExportLogsServiceRequest", formats::json::parse(text).value_or(nullptr));
        }

        auto items(const formats::json::value& holder, std::string_view name)
            -> std::span<const formats::json::value> {
            constexpr auto none = std::span<const formats::json::value>{};
            const auto found = holder.find(name);
            return found ? found->get().as_array().value_or(none) : none;
        }

        auto summary_of(const received_request& request) -> std::string {
            const auto content = content_of(request);
            const auto text_at = [](const auto& found) -> std::string_view {
                return found ? found->get().as_string().value_or("?") : "-";
            };

            auto summary = std::string{};
            for (const auto& logs : items(content, "resourceLogs")) {
                for (const auto& scope : items(logs, "scopeLogs")) {
                    summary += text_at(scope.find("scope", "name"));
                    for (const auto& record : items(scope, "logRecords")) {
                        summary += ' ';
                        summary += text_at(record.find("body", "stringValue"));
                    }
                    summary += ';';
                }
            }

            return summary;
        }

        auto resource_of(const received_request& request) -> std::map<std::string, std::string> {
            const auto content = content_of(request);
            auto attributes = std::map<std::string, std::string>{};
            for (const auto& logs : items(content, "resourceLogs")) {
                for (const auto& attribute : items(logs.find("resource")->get(), "attributes")) {
                    const auto [place, added] = attributes.emplace(
                        attribute.find("key")->get().as_string().value_or("?"),
                        attribute.find("value", "stringValue")->get().as_string().value_or("?"));
                    EXPECT_TRUE(added) << place->first << " twice";
                }
            }

            return attributes;
        }

        auto listen_locally() -> std::expected<net::socket, rei::error> {
            auto listener = net::socket::make(net::communication_domain::ipv4, net::transport_protocol::tcp);
            if (!listener) {
                return listener;
            }

            return listener->set_timeout(longest_wait)
                .and_then([&] -> std::expected<void, rei::error> {
                    return listener->bind({.address = "127.0.0.1", .port = 0});
                })
                .and_then([&] -> std::expected<void, rei::error> { return listener->listen(); })
                .transform([&] -> net::socket { return std::move(*listener); });
        }

        auto url_of(const net::socket& listener) -> std::string {
            return std::format("http://127.0.0.1:{}/v1/logs", listener.local_endpoint().value().port);
        }

        struct release_at_end {
            std::binary_semaphore& semaphore;

            explicit release_at_end(std::binary_semaphore& released) : semaphore(released) {}
            release_at_end(const release_at_end&) = delete;
            auto operator=(const release_at_end&) -> release_at_end& = delete;
            ~release_at_end() { semaphore.release(); }
        };

        auto write_all(const log::otlp& sink, std::span<const std::string_view> messages,
                       log::level level = log::level::info) -> void {
            for (const auto message : messages) {
                EXPECT_TRUE(sink.write({.level = level, .message = message}));
            }
        }
    } // namespace

    TEST(log_otlp, both_encodings_say_the_same) {
        const auto time =
            std::chrono::sys_days{std::chrono::December / 22 / 2026} + 12h + 4min + 31s + 208'123us;
        const auto before_1970 = std::chrono::system_clock::time_point{std::chrono::seconds{-1}};
        const auto place = app::run();
        const auto values = std::to_array<log::named_value>({
            {.name = "flag", .value = false, .in_message = true},
            {.name = "low", .value = std::numeric_limits<std::int64_t>::min()},
            {.name = "count", .value = std::uint64_t{7}},
            {.name = "beyond", .value = std::numeric_limits<std::uint64_t>::max()},
            {.name = "single", .value = 0.1F},
            {.name = "double", .value = -2.5e-300},
            {.name = "whole", .value = 3.0},
            {.name = "none", .value = std::numeric_limits<double>::quiet_NaN()},
            {.name = "above", .value = std::numeric_limits<double>::infinity()},
            {.name = "below", .value = -std::numeric_limits<float>::infinity()},
            {.name = "empty", .value = ""sv},
            {.name = "a \"name\"", .value = "b\xFF\xE2\x82 \x01\n\u0085\u00E9\0c"sv},
        });
        const auto failures = std::to_array<log::named_value>({
            {
                .name = "why",
                .value =
                    log::error_value{
                        .code = net::error_code::protocol_error,
                        .detail = "10.0.0.1:80",
                    },
            },
            {.name = "also", .value = log::error_value{.code = log::error_code::bad_pattern}},
        });
        const auto own = std::to_array<log::named_value>({
            {.name = "thread.id", .value = "pool-1"sv},
            {.name = "code.line.number", .value = std::int64_t{5}},
            {.name = "why", .value = log::error_value{.code = log::error_code::bad_pattern}},
            {.name = "exception.type", .value = "timeout"sv},
        });

        const auto attribute = [](std::string_view name, std::string_view kind,
                                  formats::json::value value) -> formats::json::value {
            return formats::json::object{
                {"key", name},
                {"value", formats::json::object{{kind, std::move(value)}}},
            };
        };
        const auto record = [](std::uint32_t severity, std::string_view word, std::string_view body,
                               formats::json::array attributes,
                               std::string_view time = "1797941071208123000") -> formats::json::value {
            return formats::json::object{
                {"timeUnixNano", time},
                {"observedTimeUnixNano", time},
                {"severityNumber", severity},
                {"severityText", word},
                {"body", formats::json::object{{"stringValue", body}}},
                {"attributes", std::move(attributes)},
            };
        };
        const auto thread = attribute("thread.id", "intValue", "7");
        const auto expected = formats::json::array{
            record(1, "trace", "failed \"twice\"\n",
                   {
                       attribute("flag", "boolValue", false),
                       attribute("low", "intValue", "-9223372036854775808"),
                       attribute("count", "intValue", "7"),
                       attribute("beyond", "stringValue", "18446744073709551615"),
                       attribute("single", "doubleValue", 0.10000000149011612),
                       attribute("double", "doubleValue", -2.5e-300),
                       attribute("whole", "doubleValue", 3.0),
                       attribute("none", "doubleValue", "NaN"),
                       attribute("above", "doubleValue", "Infinity"),
                       attribute("below", "doubleValue", "-Infinity"),
                       attribute("empty", "stringValue", ""),
                       attribute("a \"name\"", "stringValue", "b\uFFFD\uFFFD\uFFFD \x01\n\u0085\u00E9\0c"sv),
                       thread,
                   }),
            record(5, "debug", "",
                   {
                       attribute("why", "stringValue", "protocol error: 10.0.0.1:80"),
                       attribute("also", "stringValue", "bad pattern"),
                       thread,
                       attribute("code.file.path", "stringValue", place.file_name()),
                       attribute("code.line.number", "intValue", std::to_string(place.line())),
                       attribute("code.function.name", "stringValue", "app::run"),
                       attribute("exception.type", "stringValue", "rei.net:3"),
                       attribute("exception.message", "stringValue", "protocol error: 10.0.0.1:80"),
                   }),
            record(9, "info", "",
                   {
                       attribute("thread.id", "stringValue", "pool-1"),
                       attribute("code.line.number", "intValue", "5"),
                       attribute("why", "stringValue", "bad pattern"),
                       attribute("exception.type", "stringValue", "timeout"),
                       attribute("code.file.path", "stringValue", place.file_name()),
                       attribute("code.function.name", "stringValue", "app::run"),
                       attribute("exception.message", "stringValue", "bad pattern"),
                   }),
            record(13, "warning", "", {thread}),
            record(17, "error", "", {thread}),
            record(21, "critical", "", {thread}, "0"),
        };

        auto collector = tests::collector{};
        for (const auto encoding : encodings) {
            for (const auto gzip : {false, true}) {
                const auto sink = log::otlp::make({
                    .endpoint = collector.url(),
                    .encoding = encoding,
                    .gzip = gzip,
                    .delay = never,
                });
                ASSERT_TRUE(sink) << sink.error().detail();

                (void)sink->write({
                    .time = time,
                    .level = log::level::trace,
                    .message = "failed \"twice\"\n",
                    .fields = values,
                    .thread = 7,
                });
                (void)sink->write({
                    .time = time,
                    .level = log::level::debug,
                    .fields = failures,
                    .location = place,
                    .thread = 7,
                });
                (void)sink->write({.time = time, .fields = own, .location = place, .thread = 7});
                (void)sink->write({.time = time, .level = log::level::warning, .thread = 7});
                (void)sink->write({.time = time, .level = log::level::error, .thread = 7});
                (void)sink->write({.time = before_1970, .level = log::level::critical, .thread = 7});
                EXPECT_TRUE(sink->flush());

                auto records = formats::json::array{};
                for (const auto& request : collector.take(1)) {
                    EXPECT_EQ(request.headers.find("Content-Encoding").has_value(), gzip);
                    const auto content = content_of(request);
                    for (const auto& logs : items(content, "resourceLogs")) {
                        for (const auto& scope : items(logs, "scopeLogs")) {
                            for (const auto& each : items(scope, "logRecords")) {
                                records.push_back(each);
                            }
                        }
                    }
                }
                EXPECT_TRUE(records == expected)
                    << formats::json::serialize(records).value_or("?") << "\nis not\n"
                    << formats::json::serialize(expected).value_or("?");
            }
        }
    }

    TEST(log_otlp, records_are_grouped_by_logger) {
        auto collector = tests::collector{};
        for (const auto encoding : encodings) {
            const auto sink =
                log::otlp::make({.endpoint = collector.url(), .encoding = encoding, .delay = never});
            ASSERT_TRUE(sink) << sink.error().detail();

            (void)sink->write({.logger = "net", .message = "1"});
            (void)sink->write({.message = "2"});
            (void)sink->write({.logger = "db", .message = "3"});
            (void)sink->write({.logger = "net", .message = "4"});
            EXPECT_TRUE(sink->flush());

            const auto requests = collector.take(1);
            ASSERT_EQ(requests.size(), 1);
            EXPECT_EQ(summary_of(requests.front()), "- 2;db 3;net 1 4;");
        }
    }

    TEST(log_otlp, the_service_always_has_a_name) {
        const auto version = std::format("{}.{}.{}", REI_VERSION_MAJOR, REI_VERSION_MINOR, REI_VERSION_PATCH);
        const auto* const module_version = std::getenv("REI_VERSION");
        ASSERT_NE(module_version, nullptr);
        EXPECT_EQ(version, module_version);

        auto collector = tests::collector{};
        const auto send = [&collector](log::otlp_options options) -> received_request {
            options.endpoint = collector.url();
            const auto sink = log::otlp::make(std::move(options));
            EXPECT_TRUE(sink && sink->write({.message = "1"}) && sink->flush());

            const auto requests = collector.take(1);
            return requests.empty() ? received_request{} : requests.front();
        };

        const auto plain = send({});
        auto resource = resource_of(plain);
        EXPECT_TRUE(resource["service.name"].starts_with("unknown_service:otlp_tests"));
        resource.erase("service.name");
        EXPECT_EQ(resource, (std::map<std::string, std::string>{
                                {"telemetry.sdk.language", "cpp"},
                                {"telemetry.sdk.name", "rei"},
                                {"telemetry.sdk.version", version},
                            }));
        EXPECT_EQ(plain.headers.find("User-Agent"), std::format("rei-OTLP-Exporter-Cpp/{}", version));

        auto options = log::otlp_options{
            .service = "shop",
            .resource = {{"service.name", "shadowed"}, {"zone", "a"}, {"zone", "b"}},
        };
        options.client.headers.add("User-Agent", "shop/2");
        const auto named = send(options);
        EXPECT_EQ(resource_of(named)["service.name"], "shop");
        EXPECT_EQ(resource_of(named)["zone"], "b");
        EXPECT_EQ(named.headers.find("User-Agent"), "shop/2");

        const auto by_resource = send({.resource = {{"service.name", "stock"}}});
        EXPECT_EQ(resource_of(by_resource)["service.name"], "stock");
    }

    TEST(log_otlp, a_batch_goes_when_it_is_full_urgent_late_or_flushed) {
        auto collector = tests::collector{};
        auto ports = std::set<std::uint16_t>{};
        const auto summaries = [&](std::size_t count) -> std::vector<std::string> {
            auto taken = std::vector<std::string>{};
            for (const auto& request : collector.take(count)) {
                ports.insert(request.port);
                taken.push_back(summary_of(request));
            }
            return taken;
        };
        using lines = std::vector<std::string>;

        const auto sink = log::otlp::make({.endpoint = collector.url(), .batch = 3, .delay = never});
        ASSERT_TRUE(sink) << sink.error().detail();

        write_all(*sink, {{"1", "2", "3"}});
        EXPECT_EQ(summaries(1), (lines{"- 1 2 3;"})) << "a full batch";

        write_all(*sink, {{"4"}});
        write_all(*sink, {{"5"}}, log::level::error);
        EXPECT_EQ(summaries(1), (lines{"- 4 5;"})) << "a line at error";

        write_all(*sink, {{"6", "7", "8", "9", "10"}});
        EXPECT_TRUE(sink->flush());
        EXPECT_EQ(summaries(2), (lines{"- 6 7 8;", "- 9 10;"})) << "a flush";
        EXPECT_TRUE(sink->flush()) << "a flush of nothing";

        log::otlp{*sink}.level(log::level::warning);
        EXPECT_EQ(sink->level(), log::level::warning);
        write_all(*sink, {{"11"}});
        write_all(*sink, {{"12"}}, log::level::warning);
        EXPECT_TRUE(sink->flush());
        EXPECT_EQ(summaries(1), (lines{"- 12;"})) << "a level";
        EXPECT_EQ(ports.size(), 1) << "the batches share a connection";

        const auto small = log::otlp::make({.endpoint = collector.url(), .queue = 2, .delay = never});
        ASSERT_TRUE(small) << small.error().detail();
        write_all(*small, {{"13", "14"}});
        EXPECT_EQ(summaries(1), (lines{"- 13 14;"})) << "a full queue";

        auto errors = error_list{};
        const auto quick = log::otlp::make({
            .endpoint = collector.url(),
            .delay = 1ms,
            .on_error = errors.handler(),
        });
        ASSERT_TRUE(quick) << quick.error().detail();
        collector.answer({{.status = net::http::status::bad_request, .headers = {}, .body = {}}});
        write_all(*quick, {{"15"}});
        EXPECT_EQ(summaries(1), (lines{"- 15;"})) << "the delay";
        write_all(*quick, {{"16"}});
        EXPECT_EQ(summaries(1), (lines{"- 16;"})) << "a batch after one that failed";
    }

    TEST(log_otlp, sends_again_only_what_may_be_sent_again) {
        using net::http::status;

        auto errors = error_list{};
        auto collector = tests::collector{};
        const auto sink = log::otlp::make({
            .endpoint = collector.url(),
            .delay = never,
            .on_error = errors.handler(),
        });
        ASSERT_TRUE(sink) << sink.error().detail();

        for (const auto status : {
                 status::request_timeout,
                 status::too_many_requests,
                 status::bad_gateway,
                 status::service_unavailable,
                 status::gateway_timeout,
             }) {
            collector.answer({{.status = status, .headers = {}, .body = {}}});
            write_all(*sink, {{"1", "2", "3"}});
            EXPECT_TRUE(sink->flush()) << std::to_underlying(status);

            const auto requests = collector.take(2);
            ASSERT_EQ(requests.size(), 2) << std::to_underlying(status);
            EXPECT_EQ(requests[0].body, requests[1].body);
        }
        EXPECT_TRUE(errors.take().empty());

        using final_answer = std::tuple<status, std::string_view, std::string_view, std::string_view>;
        constexpr auto protobuf = "application/x-protobuf"sv;
        constexpr auto json = "application/json; charset=utf-8"sv;
        constexpr auto partial = "2 of 3 records, status 200 OK"sv;
        constexpr auto unreadable = "an answer to 3 records that cannot be read, status 200 OK"sv;
        const auto endless = std::string((4uz * 1024 * 1024) + 1, ' ');
        constexpr auto eleven_byte_tag = "\x8A\x80\x80\x80\x80\x80\x80\x80\x80\x80\x00\x02\x08\x02"sv;
        const auto answers = std::to_array<final_answer>({
            {status::found, json, "words", "3 of 3 records, status 302 Found"},
            {status::bad_request, json, "words", "3 of 3 records, status 400 Bad Request"},
            {status::not_found, json, "words", "3 of 3 records, status 404 Not Found"},
            {status::internal_server_error, json, "words", "3 of 3 records, status 500 Internal"},
            {status::not_implemented, json, "words", "3 of 3 records, status 501 Not Implemented"},
            {status::insufficient_storage, json, "words", "3 of 3 records, status 507 Insufficient"},

            {status::ok, "text/html", "words", ""},
            {status::accepted, protobuf, "", ""},
            {status::ok, protobuf, "\x0A\x07\x12\x05words", ""},
            {status::ok, protobuf, "\x12\x05words\x0A\x09\x08\x02\x12\x05words", partial},
            {status::ok, protobuf, "\x0A\x09\x08\x02\x12\x05wor", unreadable},
            {status::ok, protobuf, "\x0A\x05\x08\x02\x12\x05words", unreadable},
            {status::ok, protobuf, "\x0A\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\x01words", unreadable},
            {status::ok, protobuf, "\x0A\x01\x08", unreadable},
            {status::ok, protobuf, eleven_byte_tag, unreadable},

            {status::ok, json, "{}", ""},
            {status::ok, json, R"({"partialSuccess":{"errorMessage":"words"}})", ""},
            {status::ok, json, R"({"partialSuccess":{"rejectedLogRecords":"2"}})", partial},
            {status::ok, json, R"({"partialSuccess":{"rejectedLogRecords":2}})", partial},
            {status::ok, json, R"({"partialSuccess":{"rejectedLogRecords":"2w"}})", unreadable},
            {status::ok, json, R"({"partialSuccess":{"rejectedLogRecords":"2)", unreadable},
            {status::ok, json, endless, "3 of 3 records, message body too large"},
        });
        for (const auto& [status, type, body, error] : answers) {
            SCOPED_TRACE(std::format("status {}, {}, {}", std::to_underlying(status), type, error));
            const auto answer = net::http::response{
                .status = status,
                .headers =
                    {
                        {.name = "Content-Type", .value = type},
                        {.name = "Location", .value = "http://words.invalid/"},
                    },
                .body = body,
            };
            collector.answer({answer});
            write_all(*sink, {{"1", "2", "3"}});
            const auto flushed = sink->flush();
            const auto heard = errors.take();
            EXPECT_EQ(collector.take(1).size(), 1);
            EXPECT_EQ(flushed.has_value(), error.empty());
            ASSERT_EQ(heard.size(), error.empty() ? 0 : 1);
            if (!flushed) {
                EXPECT_EQ(flushed.error().code(), log::error_code::export_refused);
                EXPECT_TRUE(flushed.error().detail().starts_with(error)) << flushed.error().detail();
                EXPECT_FALSE(flushed.error().detail().contains("words"));
                EXPECT_EQ(heard.front().detail(), flushed.error().detail());
            }
        }

        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error().detail();
        const auto cut_off = log::otlp::make({.endpoint = url_of(*listener), .batch = 1});
        ASSERT_TRUE(cut_off) << cut_off.error().detail();

        write_all(*cut_off, {{"1"}});
        auto buffer = std::array<std::byte, 4096>{};
        {
            auto first = listener->accept();
            ASSERT_TRUE(first && first->receive(buffer));
        }
        auto second = listener->accept();
        ASSERT_TRUE(second && second->receive(buffer)) << "an exchange that was cut off";
        const auto accepted = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n"sv;
        EXPECT_TRUE(second->send(std::as_bytes(std::span{accepted})));
        EXPECT_TRUE(cut_off->flush());
    }

    TEST(log_otlp, gives_up_at_the_deadline) {
        auto errors = error_list{};
        const auto give_up = [&errors](const log::otlp& sink) -> std::string {
            const auto start = std::chrono::steady_clock::now();
            write_all(sink, {{"1", "2"}});
            const auto flushed = sink.flush();
            EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);

            EXPECT_EQ(errors.take().size(), 1);
            EXPECT_FALSE(flushed);
            const auto error = flushed.error_or(rei::error{core::error_code::unknown});
            EXPECT_EQ(error.code(), log::error_code::export_failed);
            EXPECT_TRUE(error.detail().starts_with("2 of 2 records, tries: ")) << error.detail();
            return error.detail();
        };
        const auto busy = [](std::string_view retry_after) -> net::http::response {
            return {
                .status = net::http::status::service_unavailable,
                .headers = {{.name = "Retry-After", .value = retry_after}},
                .body = {},
            };
        };

        auto collector = tests::collector{};
        const auto hasty = log::otlp::make({
            .endpoint = collector.url(),
            .delay = never,
            .timeout = 1s,
            .on_error = errors.handler(),
        });
        ASSERT_TRUE(hasty) << hasty.error().detail();

        collector.answer({}, busy("30"));
        EXPECT_TRUE(give_up(*hasty).ends_with("tries: 1, status 503 Service Unavailable"));
        EXPECT_EQ(collector.take(1).size(), 1) << "a pause that would pass the deadline";

        collector.answer({}, busy("Wed, 23 Dec 2026 12:00:00 GMT"));
        (void)give_up(*hasty);
        EXPECT_GE(collector.take(2).size(), 2) << "a date is no number of seconds";

        auto relieved = tests::collector{};
        const auto patient = log::otlp::make({.endpoint = relieved.url(), .delay = never});
        ASSERT_TRUE(patient) << patient.error().detail();
        relieved.answer({busy("1")});
        const auto start = std::chrono::steady_clock::now();
        write_all(*patient, {{"1"}});
        EXPECT_TRUE(patient->flush());
        EXPECT_GE(std::chrono::steady_clock::now() - start, 1s) << "Retry-After is waited for";
        EXPECT_EQ(relieved.take(2).size(), 2);

        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error().detail();
        const auto stalled = log::otlp::make({
            .endpoint = url_of(*listener),
            .batch = 1,
            .timeout = 1500ms,
            .on_error = errors.handler(),
        });
        ASSERT_TRUE(stalled) << stalled.error().detail();
        const auto stall = std::chrono::steady_clock::now();
        write_all(*stalled, {{"1"}});
        auto buffer = std::array<std::byte, 4096>{};
        auto first = listener->accept();
        ASSERT_TRUE(first && first->receive(buffer));
        const auto refused =
            "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nContent-Length: 0\r\n\r\n"sv;
        ASSERT_TRUE(first->send(std::as_bytes(std::span{refused})));
        const auto unanswered = listener->accept();
        ASSERT_TRUE(unanswered) << unanswered.error().detail();
        EXPECT_FALSE(stalled->flush());
        EXPECT_LT(std::chrono::steady_clock::now() - stall, 2400ms) << "the second try has the time left";
        EXPECT_EQ(errors.take().size(), 1);

        const auto closed_url = url_of(*listener);
        ASSERT_TRUE(listener->close());
        const auto unheard = log::otlp::make({
            .endpoint = closed_url,
            .delay = never,
            .timeout = 500ms,
            .on_error = errors.handler(),
        });
        ASSERT_TRUE(unheard) << unheard.error().detail();
        EXPECT_TRUE(give_up(*unheard).contains("connect"));
    }

    TEST(log_otlp, a_full_queue_drops_and_counts) {
        auto arrived = std::counting_semaphore<>{0};
        auto opened = std::counting_semaphore<>{0};
        auto collector = tests::collector{[&] -> void {
            arrived.release();
            opened.acquire();
        }};
        auto errors = error_list{};
        const auto sink = log::otlp::make({
            .endpoint = collector.url(),
            .queue = 4,
            .delay = never,
            .on_error = errors.handler(),
        });
        ASSERT_TRUE(sink) << sink.error().detail();

        write_all(*sink, {{"1"}}, log::level::error);
        ASSERT_TRUE(arrived.try_acquire_for(longest_wait));
        write_all(*sink, {{"2", "3", "4", "5", "6", "7", "8"}});
        EXPECT_TRUE(errors.take().empty()) << "a drop is told by the thread";
        opened.release(3);
        EXPECT_TRUE(sink->flush());

        write_all(*sink, {{"9"}});
        EXPECT_TRUE(sink->flush());

        const auto requests = collector.take(3);
        ASSERT_EQ(requests.size(), 3);
        EXPECT_EQ(summary_of(requests[1]), "- 2 3 4 5;");
        const auto heard = errors.take();
        ASSERT_EQ(heard.size(), 1);
        EXPECT_EQ(heard.front().code(), log::error_code::lines_dropped);
        EXPECT_TRUE(heard.front().detail().starts_with("3,")) << heard.front().detail();
    }

    TEST(log_otlp, ends_over_the_connection_it_has) {
        auto collector = tests::collector{};
        auto sink = std::optional{log::otlp::make({.endpoint = collector.url(), .delay = never})};
        ASSERT_TRUE(*sink) << sink->error().detail();

        write_all(**sink, {{"1"}});
        EXPECT_TRUE((*sink)->flush());
        write_all(**sink, {{"2"}});
        sink.reset();

        const auto requests = collector.take(2);
        ASSERT_EQ(requests.size(), 2);
        EXPECT_EQ(summary_of(requests[1]), "- 2;");
        EXPECT_EQ(requests[0].port, requests[1].port);
    }

    TEST(log_otlp, ends_in_time_without_an_answer) {
        auto errors = error_list{};
        auto listener = listen_locally();
        ASSERT_TRUE(listener) << listener.error().detail();
        auto silent = std::optional{log::otlp::make({
            .endpoint = url_of(*listener),
            .batch = 1,
            .timeout = 1s,
            .on_error = errors.handler(),
        })};
        ASSERT_TRUE(*silent) << silent->error().detail();

        write_all(**silent, {{"1", "2", "3", "4"}});
        const auto connection = listener->accept();
        ASSERT_TRUE(connection) << connection.error().detail();
        const auto start = std::chrono::steady_clock::now();
        silent.reset();
        EXPECT_LT(std::chrono::steady_clock::now() - start, 2500ms) << "one timeout, not one for each batch";
        const auto heard = errors.take();
        EXPECT_EQ(heard.size(), 4);
        for (const auto& error : heard) {
            EXPECT_EQ(error.code(), log::error_code::export_failed) << error.detail();
        }

        auto collector = tests::collector{};
        const auto later = net::http::response{
            .status = net::http::status::service_unavailable,
            .headers = {{.name = "Retry-After", .value = "4"}},
            .body = {},
        };
        collector.answer({later, later, later, later});
        auto waiting = std::optional{log::otlp::make({
            .endpoint = collector.url(),
            .batch = 1,
            .timeout = std::chrono::milliseconds::max(),
            .on_error = errors.handler(),
        })};
        ASSERT_TRUE(*waiting) << waiting->error().detail();
        write_all(**waiting, {{"1", "2"}});
        EXPECT_EQ(collector.take(1).size(), 1);
        const auto cut = std::chrono::steady_clock::now();
        waiting.reset();
        EXPECT_LT(std::chrono::steady_clock::now() - cut, 3s) << "the pause before a retry is cut";
        auto summaries = std::vector<std::string>{};
        for (const auto& request : collector.take(2)) {
            summaries.push_back(summary_of(request));
        }
        EXPECT_EQ(summaries, (std::vector<std::string>{"- 1;", "- 2;"})) << "one last try for each batch";
        EXPECT_EQ(errors.take().size(), 2);

        auto kept = std::optional<log::otlp>{};
        auto calls = std::atomic<std::uint32_t>{};
        auto written = std::binary_semaphore{0};
        auto gone = std::binary_semaphore{0};
        collector.answer({}, {.status = net::http::status::bad_request, .headers = {}, .body = {}});
        {
            auto witness = std::make_shared<release_at_end>(gone);
            auto made = log::otlp::make({
                .endpoint = collector.url(),
                .batch = 1,
                .on_error = [&, witness = std::move(witness)](const rei::error&) -> void {
                    if (calls.fetch_add(1) == 0) {
                        written.acquire();
                        (void)kept->flush();
                        kept.reset();
                    }
                },
            });
            ASSERT_TRUE(made) << made.error().detail();
            kept = std::move(*made);
        }
        write_all(*kept, {{"1", "2"}});
        written.release();
        EXPECT_TRUE(gone.try_acquire_for(longest_wait)) << "flushed and ended on its own thread";
        EXPECT_EQ(calls, 1) << "nobody is told once the last handle is gone";
        EXPECT_EQ(collector.take(2).size(), 2);
    }

#if !defined(_WIN32)
    TEST(log_otlp, lets_a_thread_go_that_cannot_end) {
        static auto is_held = std::atomic<bool>{};
        static auto is_released = std::atomic<bool>{};
        is_held = false;
        is_released = false;
        struct sigaction holds{};
        struct sigaction before{};
        holds.sa_handler = [](std::int32_t /*signal*/) -> void {
            const auto kept = errno;
            const auto pause = timespec{.tv_sec = 0, .tv_nsec = 1'000'000};
            is_held = true;
            while (!is_released) {
                ::nanosleep(&pause, nullptr);
            }
            errno = kept;
        };
        ASSERT_EQ(::sigaction(SIGUSR1, &holds, &before), 0);

        auto errors = error_list{};
        auto gone = std::binary_semaphore{0};
        auto thread = std::optional<pthread_t>{};
        auto collector = tests::collector{};
        collector.answer({{.status = net::http::status::bad_request, .headers = {}, .body = {}}});
        auto sink = std::optional{log::otlp::make({
            .endpoint = collector.url(),
            .delay = never,
            .timeout = 500ms,
            .on_error = [&, tell = errors.handler()](const rei::error& error) -> void {
                if (!thread) {
                    static thread_local const auto at_its_end = release_at_end{gone};
                    thread = ::pthread_self();
                }
                tell(error);
            },
        })};
        ASSERT_TRUE(*sink) << sink->error().detail();
        write_all(**sink, {{"1"}});
        EXPECT_FALSE((*sink)->flush());
        ASSERT_EQ(errors.take().size(), 1);

        ASSERT_EQ(::pthread_kill(*thread, SIGUSR1), 0);
        const auto deadline = std::chrono::steady_clock::now() + longest_wait;
        while (!is_held && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
        EXPECT_TRUE(is_held);
        write_all(**sink, {{"2", "3"}});
        const auto dropped = std::async(std::launch::async, [&sink] -> void { sink.reset(); });
        EXPECT_EQ(dropped.wait_for(4s), std::future_status::ready) << "timeout and a second are 1.5 s";
        const auto heard = errors.take();
        is_released = true;
        EXPECT_TRUE(gone.try_acquire_for(longest_wait)) << "the thread ends once it can";
        dropped.wait();
        ::sigaction(SIGUSR1, &before, nullptr);

        ASSERT_EQ(heard.size(), 1);
        EXPECT_EQ(heard.front().code(), log::error_code::export_failed);
        EXPECT_EQ(heard.front().detail(), "2 of 2 records, not sent before the end");
        EXPECT_TRUE(errors.take().empty()) << "nobody is told once the last handle is gone";
    }
#endif

    TEST(log_otlp, reads_the_environment_only_when_asked) {
        auto collector = tests::collector{};
        auto environment = tests::environment{};
        environment.set("OTEL_EXPORTER_OTLP_ENDPOINT", collector.url("/base"));
        environment.set("OTEL_EXPORTER_OTLP_HEADERS", "api-key = a%2Cb , x-shop=1=2,");
        environment.set("OTEL_EXPORTER_OTLP_PROTOCOL", "HTTP/JSON");
        environment.set("OTEL_EXPORTER_OTLP_COMPRESSION", "gzip");
        environment.set("OTEL_EXPORTER_OTLP_TIMEOUT", "1500");
        environment.set("OTEL_RESOURCE_ATTRIBUTES", "service.name=shadowed,zone=caf%C3%A9,a%3Db=c%20d");
        environment.set("OTEL_SERVICE_NAME", "shop");
        environment.set("OTEL_BLRP_MAX_QUEUE_SIZE", "64");
        environment.set("OTEL_BLRP_MAX_EXPORT_BATCH_SIZE", "16");
        environment.set("OTEL_BLRP_SCHEDULE_DELAY", "250");

        const auto program = log::otlp_options{
            .endpoint = collector.url(),
            .service = "program",
            .resource = {{"zone", "none"}, {"kind", "till"}},
        };
        const auto send = [&collector](const log::otlp_options& options) -> received_request {
            const auto sink = log::otlp::make(options);
            EXPECT_TRUE(sink && sink->write({.message = "1"}) && sink->flush());

            const auto requests = collector.take(1);
            return requests.empty() ? received_request{} : requests.front();
        };

        const auto unasked = send(program);
        EXPECT_EQ(unasked.path, "/v1/logs");
        EXPECT_EQ(unasked.headers.find("Content-Type"), "application/x-protobuf");
        EXPECT_FALSE(unasked.headers.find("Content-Encoding"));
        EXPECT_FALSE(unasked.headers.find("api-key"));
        EXPECT_EQ(resource_of(unasked)["service.name"], "program");

        const auto read = log::otlp_environment(program);
        ASSERT_TRUE(read) << read.error().detail();
        EXPECT_EQ(read->timeout, 1500ms);
        EXPECT_EQ(read->queue, 64);
        EXPECT_EQ(read->batch, 16);
        EXPECT_EQ(read->delay, 250ms);
        const auto asked = send(*read);
        EXPECT_EQ(asked.path, "/base/v1/logs");
        EXPECT_EQ(asked.headers.find("Content-Type"), "application/json");
        EXPECT_EQ(asked.headers.find("Content-Encoding"), "gzip");
        EXPECT_EQ(asked.headers.find("api-key"), "a,b");
        EXPECT_EQ(asked.headers.find("x-shop"), "1=2");
        auto resource = resource_of(asked);
        EXPECT_EQ(resource["service.name"], "shop");
        EXPECT_EQ(resource["zone"], "caf\u00E9");
        EXPECT_EQ(resource["kind"], "till");
        EXPECT_EQ(resource["a=b"], "c d");

        environment.set("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", collector.url("/own/"));
        environment.set("OTEL_EXPORTER_OTLP_LOGS_HEADERS", "x-own=1");
        environment.set("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL", "http/protobuf");
        environment.set("OTEL_EXPORTER_OTLP_LOGS_COMPRESSION", "none");
        environment.set("OTEL_EXPORTER_OTLP_LOGS_TIMEOUT", "0");
        const auto own = log::otlp_environment(program);
        ASSERT_TRUE(own) << own.error().detail();
        EXPECT_EQ(own->endpoint, collector.url("/own/"));
        EXPECT_EQ(own->client.headers, (net::http::headers{{.name = "x-own", .value = "1"}}));
        EXPECT_EQ(own->encoding, log::otlp_encoding::protobuf);
        EXPECT_FALSE(own->gzip);
        EXPECT_EQ(own->timeout, std::chrono::milliseconds::max());

        environment.set("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "");
        environment.set("OTEL_EXPORTER_OTLP_ENDPOINT", collector.url(""));
        environment.set("OTEL_SERVICE_NAME", "");
        const auto empty = log::otlp_environment(program);
        ASSERT_TRUE(empty) << empty.error().detail();
        EXPECT_EQ(empty->endpoint, collector.url("/v1/logs"));
        EXPECT_EQ(empty->service, "shadowed");

        using core::error_code;
        for (const auto& [name, value, code] :
             std::to_array<std::tuple<std::string, std::string, core::error_code>>({
                 {"OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "secret:4318", error_code::not_supported},
                 {"OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "ftp://secret/", error_code::not_supported},
                 {"OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "http://secret:0x1/", error_code::invalid_argument},
                 {"OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "http://a:secret@b/", error_code::invalid_argument},
                 {"OTEL_EXPORTER_OTLP_LOGS_HEADERS", "secret", error_code::invalid_argument},
                 {"OTEL_EXPORTER_OTLP_LOGS_HEADERS", "=secret", error_code::invalid_argument},
                 {"OTEL_EXPORTER_OTLP_LOGS_HEADERS", "key=secret%0g", error_code::invalid_argument},
                 {"OTEL_EXPORTER_OTLP_LOGS_HEADERS", "key=secret%0", error_code::invalid_argument},
                 {"OTEL_EXPORTER_OTLP_LOGS_HEADERS", "key=secret%0A", error_code::invalid_argument},
                 {"OTEL_EXPORTER_OTLP_LOGS_PROTOCOL", "grpc", error_code::not_supported},
                 {"OTEL_EXPORTER_OTLP_LOGS_COMPRESSION", "secret", error_code::not_supported},
                 {"OTEL_EXPORTER_OTLP_LOGS_TIMEOUT", "10secret", error_code::invalid_argument},
                 {"OTEL_EXPORTER_OTLP_LOGS_TIMEOUT", "-1", error_code::invalid_argument},
                 {"OTEL_BLRP_MAX_QUEUE_SIZE", "0", error_code::invalid_argument},
                 {"OTEL_BLRP_MAX_EXPORT_BATCH_SIZE", "0", error_code::invalid_argument},
                 {"OTEL_BLRP_SCHEDULE_DELAY", "99999999999", error_code::invalid_argument},
                 {"OTEL_RESOURCE_ATTRIBUTES", "secret", error_code::invalid_argument},
             })) {
            auto wrong = tests::environment{};
            wrong.set(name, value);
            const auto refused = log::otlp_environment();
            ASSERT_FALSE(refused) << name << '=' << value;
            EXPECT_EQ(refused.error().code(), code) << name << '=' << value;
            EXPECT_TRUE(refused.error().detail().starts_with(name + ": ")) << refused.error().detail();
            EXPECT_FALSE(refused.error().detail().contains("secret")) << refused.error().detail();
        }
    }

    TEST(log_otlp, make_refuses_what_it_could_not_do) {
        for (const auto* const endpoint :
             {"collector:4318", "ftp://collector/", "http://", "http://a:b@c/"}) {
            EXPECT_FALSE(log::otlp::make({.endpoint = endpoint})) << endpoint;
        }
        EXPECT_FALSE(log::otlp::make({.queue = 0}));
        EXPECT_FALSE(log::otlp::make({.batch = 0}));
        EXPECT_FALSE(log::otlp::make({.timeout = 0ms}));

        auto impatient = net::http::client_options{};
        impatient.timeout = 2s;
        auto following = net::http::client_options{};
        following.max_redirects = 1;
        for (const auto& [client, field] : {
                 std::pair{impatient, "client.timeout "sv},
                 std::pair{following, "client.max_redirects "sv},
             }) {
            const auto refused = log::otlp::make({.client = client});
            ASSERT_FALSE(refused) << field;
            EXPECT_EQ(refused.error().code(), core::error_code::invalid_argument);
            EXPECT_TRUE(refused.error().detail().starts_with(field)) << refused.error().detail();
        }

        auto environment = tests::environment{};
        environment.set("SSL_CERT_FILE", "/there/is/no/such/file");
        EXPECT_FALSE(log::otlp::make({.endpoint = "https://localhost/"})) << "no roots to trust";
    }
} // namespace rei::log::tests
