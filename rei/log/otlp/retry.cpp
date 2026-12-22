#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/log/error_code.hpp"
#include "rei/log/otlp/detail.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/client.hpp"
#include "rei/net/http/connection.hpp"
#include "rei/net/http/error_code.hpp"
#include "rei/net/tls/error_code.hpp"

namespace rei::log::detail {
    namespace {
        using namespace std::chrono_literals;

        inline constexpr auto first_pause = std::chrono::nanoseconds{100ms};
        inline constexpr auto longest_pause = std::chrono::nanoseconds{5s};

        inline constexpr auto retried_statuses = std::array{
            net::http::status::request_timeout, net::http::status::too_many_requests,
            net::http::status::bad_gateway,     net::http::status::service_unavailable,
            net::http::status::gateway_timeout,
        };

        struct failed_try {
            std::string reason;
            std::chrono::nanoseconds pause{};
        };

        auto try_once(net::http::client& client, const net::http::client_request& request,
                      std::size_t records) -> std::expected<std::optional<failed_try>, rei::error> {
            const auto answer = client.send(request);
            if (!answer) {
                const auto code = answer.error().code();
                auto reason = std::format("{}: {}", code.message(), answer.error().detail());
                if (code == net::tls::error_code::certificate_rejected ||
                    code.category() == core::make_error_code(core::error_code::unknown).category() ||
                    code.category() ==
                        net::http::make_error_code(net::http::error_code::bad_header).category()) {
                    return std::unexpected(
                        rei::error{log::error_code::export_refused,
                                   std::format("{0} of {0} records, {1}", records, reason)});
                }

                return failed_try{.reason = std::move(reason)};
            }

            const auto status = std::format("status {} {}", std::to_underlying(answer->status),
                                            net::http::reason_phrase(answer->status));
            if (std::ranges::contains(retried_statuses, answer->status)) {
                const auto after = answer->headers.find("Retry-After").value_or("");
                auto seconds = std::uint32_t{};
                const auto* const end = after.data() + after.size();
                const auto read = std::from_chars(after.data(), end, seconds);
                const auto asked = read.ec == std::errc{} && read.ptr == end;
                return failed_try{.reason = status, .pause = std::chrono::seconds{asked ? seconds : 0}};
            }
            if (answer->status < net::http::status::ok ||
                answer->status >= net::http::status::multiple_choices) {
                return std::unexpected(rei::error{log::error_code::export_refused,
                                                  std::format("{0} of {0} records, {1}", records, status)});
            }

            const auto text = answer->body.text();
            const auto given = answer->headers.find("Content-Type").value_or("");
            const auto type = given.substr(0, given.find_first_of("; "));
            auto rejections = std::optional<std::int64_t>{0};
            if (!text.empty() && core::ascii_iequals(type, protobuf_type)) {
                rejections = detail::read_protobuf_rejections(text);
            } else if (!text.empty() && core::ascii_iequals(type, json_type)) {
                rejections = detail::read_json_rejections(text);
            }
            if (!rejections) {
                return std::unexpected(rei::error{
                    log::error_code::export_refused,
                    std::format("an answer to {} records that cannot be read, {}", records, status)});
            }
            if (*rejections > 0) {
                return std::unexpected(
                    rei::error{log::error_code::export_refused,
                               std::format("{} of {} records, {}", *rejections, records, status)});
            }

            return std::nullopt;
        }
    } // namespace

    auto exporter::_send(const net::http::client_request& request, std::size_t records)
        -> std::expected<void, rei::error> {
        const auto deadline = net::http::deadline_after(m_options.timeout);
        auto failed = failed_try{.reason = "no time left"};
        auto tries = 0uz;
        auto end = _pause(0ns);

        for (auto pause = first_pause;; pause = std::min(pause * 2, longest_pause)) {
            const auto left = std::chrono::ceil<std::chrono::milliseconds>(
                std::min(deadline, end.value_or(deadline)) - std::chrono::steady_clock::now());
            if (left <= 0ms) {
                break;
            }

            auto client = m_client;
            if (tries > 0 || m_options.timeout - left > wait_past_the_end / 2) {
                auto options = m_options.client;
                options.timeout = left;
                client = net::http::client{std::move(options)};
            }

            auto tried = try_once(client, request, records);
            if (!tried) {
                return std::unexpected(std::move(tried).error());
            }
            if (!*tried) {
                return {};
            }

            tries++;
            failed = std::move(**tried);

            const auto jittered = std::uniform_int_distribution{pause.count() / 2, pause.count()}(m_random);
            const auto wait = std::max(std::chrono::nanoseconds{jittered}, failed.pause);
            if (end || wait >= deadline - std::chrono::steady_clock::now()) {
                break;
            }

            end = _pause(wait);
        }

        return std::unexpected(
            rei::error{log::error_code::export_failed,
                       std::format("{0} of {0} records, tries: {1}, {2}", records, tries, failed.reason)});
    }
} // namespace rei::log::detail
