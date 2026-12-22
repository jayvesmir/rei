#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <format>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/log/otlp.hpp"
#include "rei/log/otlp/detail.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/h1.hpp"

namespace rei::log {
    namespace {
        struct variable {
            std::string name;
            std::string text;
        };

        using name_and_text = std::pair<std::string, std::string>;

        auto read_variable(std::string name) -> std::optional<variable> {
            const auto* const text = std::getenv(name.c_str());
            if (text == nullptr || std::string_view{text}.empty()) {
                return std::nullopt;
            }

            return variable{.name = std::move(name), .text = text};
        }

        auto read_exporter_variable(std::string_view option) -> std::optional<variable> {
            return read_variable(std::format("OTEL_EXPORTER_OTLP_LOGS_{}", option))
                .or_else([option] -> std::optional<variable> {
                    return read_variable(std::format("OTEL_EXPORTER_OTLP_{}", option));
                });
        }

        auto parse_number(const std::optional<variable>& from, std::uint32_t smallest)
            -> std::expected<std::optional<std::uint32_t>, rei::error> {
            if (!from) {
                return std::nullopt;
            }

            auto number = std::uint32_t{};
            const auto* const end = from->text.data() + from->text.size();
            const auto read = std::from_chars(from->text.data(), end, number);
            if (read.ec != std::errc{} || read.ptr != end || number < smallest) {
                return std::unexpected(
                    rei::error{core::error_code::invalid_argument,
                               std::format("{}: not a whole number from {} up", from->name, smallest)});
            }

            return number;
        }

        auto trim(std::string_view text) -> std::string_view {
            constexpr auto blanks = std::string_view{" \t"};
            text.remove_prefix(std::min(text.find_first_not_of(blanks), text.size()));
            return text.substr(0, text.find_last_not_of(blanks) + 1);
        }

        auto percent_decode(std::string_view text) -> std::optional<std::string> {
            auto decoded = std::string{};
            while (!text.empty()) {
                if (text.front() != '%') {
                    decoded += text.front();
                    text.remove_prefix(1);
                    continue;
                }

                const auto digits = text.substr(1, 2);
                const auto* const end = digits.data() + digits.size();
                auto byte = std::uint8_t{};
                if (digits.size() < 2 || std::from_chars(digits.data(), end, byte, 16).ptr != end) {
                    return std::nullopt;
                }

                decoded += static_cast<char>(byte);
                text.remove_prefix(3);
            }

            return decoded;
        }

        auto parse_list(const variable& from) -> std::expected<std::vector<name_and_text>, rei::error> {
            auto list = std::vector<name_and_text>{};
            for (const auto part : std::views::split(from.text, ',')) {
                const auto entry = trim(std::string_view{part});
                if (entry.empty()) {
                    continue;
                }

                const auto equals = std::min(entry.find('='), entry.size());
                auto name = percent_decode(trim(entry.substr(0, equals)));
                auto text = percent_decode(trim(entry.substr(std::min(equals + 1, entry.size()))));
                if (equals == entry.size() || !name || name->empty() || !text) {
                    return std::unexpected(
                        rei::error{core::error_code::invalid_argument,
                                   from.name + ": not a list of name=value, percent-encoded"});
                }

                list.emplace_back(std::move(*name), std::move(*text));
            }

            return list;
        }
    } // namespace

    auto otlp_environment(log::otlp_options base) -> std::expected<log::otlp_options, rei::error> {
        const auto own_endpoint = read_variable("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT");
        if (const auto endpoint =
                own_endpoint ? own_endpoint : read_variable("OTEL_EXPORTER_OTLP_ENDPOINT")) {
            auto url = detail::check_endpoint(endpoint->text);
            if (!url) {
                return std::unexpected(
                    rei::error{url.error().code(), endpoint->name + ": " + url.error().detail()});
            }
            if (!own_endpoint) {
                const auto path = std::string{url->path()};
                const auto joined = url->path(path + (path.ends_with('/') ? "v1/logs" : "/v1/logs"));
                if (!joined) {
                    return std::unexpected(joined.error());
                }
            }

            base.endpoint = url->serialize();
        }

        if (const auto headers = read_exporter_variable("HEADERS")) {
            const auto list = parse_list(*headers);
            if (!list) {
                return std::unexpected(list.error());
            }

            auto head = net::http::request_head{.method = "POST", .target = "/", .headers = {}};
            for (const auto& [name, text] : *list) {
                base.client.headers.set(name, text);
                head.headers.push_back({.name = name, .value = text});
            }
            auto unused = std::vector<std::byte>{};
            if (!net::http::h1::serialize_head(head, unused)) {
                return std::unexpected(rei::error{core::error_code::invalid_argument,
                                                  headers->name + ": a header that HTTP does not allow"});
            }
        }

        if (const auto protocol = read_exporter_variable("PROTOCOL")) {
            if (core::ascii_iequals(protocol->text, "http/protobuf")) {
                base.encoding = otlp_encoding::protobuf;
            } else if (core::ascii_iequals(protocol->text, "http/json")) {
                base.encoding = otlp_encoding::json;
            } else {
                return std::unexpected(rei::error{core::error_code::not_supported,
                                                  protocol->name + ": neither http/protobuf nor http/json"});
            }
        }

        if (const auto compression = read_exporter_variable("COMPRESSION")) {
            base.gzip = core::ascii_iequals(compression->text, "gzip");
            if (!base.gzip && !core::ascii_iequals(compression->text, "none")) {
                return std::unexpected(rei::error{core::error_code::not_supported,
                                                  compression->name + ": neither gzip nor none"});
            }
        }

        const auto timeout = parse_number(read_exporter_variable("TIMEOUT"), 0);
        const auto delay = parse_number(read_variable("OTEL_BLRP_SCHEDULE_DELAY"), 0);
        const auto queue = parse_number(read_variable("OTEL_BLRP_MAX_QUEUE_SIZE"), 1);
        const auto batch = parse_number(read_variable("OTEL_BLRP_MAX_EXPORT_BATCH_SIZE"), 1);
        for (const auto& number : {timeout, delay, queue, batch}) {
            if (!number) {
                return std::unexpected(number.error());
            }
        }
        if (*timeout) {
            base.timeout =
                **timeout == 0 ? std::chrono::milliseconds::max() : std::chrono::milliseconds{**timeout};
        }
        if (*delay) {
            base.delay = std::chrono::milliseconds{**delay};
        }
        base.queue = queue->value_or(base.queue);
        base.batch = batch->value_or(base.batch);

        if (const auto attributes = read_variable("OTEL_RESOURCE_ATTRIBUTES")) {
            const auto list = parse_list(*attributes);
            if (!list) {
                return std::unexpected(list.error());
            }

            for (const auto& [name, text] : *list) {
                if (name == "service.name") {
                    base.service = text;
                } else {
                    base.resource.emplace_back(name, text);
                }
            }
        }
        if (const auto service = read_variable("OTEL_SERVICE_NAME")) {
            base.service = service->text;
        }

        return base;
    }
} // namespace rei::log
