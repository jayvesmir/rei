#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <format>
#include <list>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "rei/core/ascii.hpp"
#include "rei/core/bytes.hpp"
#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/endpoint.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/connection.hpp"
#include "rei/net/http/detail.hpp"
#include "rei/net/http/error_code.hpp"
#include "rei/net/http/h1.hpp"
#include "rei/net/http/server.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/tls.hpp"
#include "rei/net/tls/error_code.hpp"
#include "rei/net/transport.hpp"

namespace rei::net::http {
    struct server::session {
        std::optional<http::connection<net::any_stream>> connection;
        bool idle{};
        bool upgraded{};
    };

    namespace {
        using namespace std::chrono_literals;

        constexpr auto accept_wait = 250ms;
        constexpr auto accept_retry_delay = 100ms;
        constexpr auto drain_limit = 256uz * 1024;
        constexpr auto copy_size = 16uz * 1024;
        constexpr auto linger_wait = 100ms;
        constexpr auto unread_linger_wait = 2s;
        constexpr auto linger_limit = 10s;

        auto is_http_error(const std::error_code& code) -> bool {
            return code.category() == http::make_error_code(http::error_code::bad_header).category();
        }

        // The peer left or went quiet, which happens and isn't worth a report.
        auto is_peer_failure(const std::error_code& code) -> bool {
            return code == net::error_code::connection_closed || code == tls::error_code::truncated ||
                   code == net::error_code::timed_out;
        }

        // std::nullopt when the peer is gone and nothing should be sent.
        auto error_status(const rei::error& error) -> std::optional<http::status> {
            const auto code = error.code();

            if (code == net::error_code::connection_closed || code == tls::error_code::truncated) {
                return std::nullopt;
            }
            if (code == net::error_code::timed_out) {
                return http::status::request_timeout;
            }
            if (!is_http_error(code)) {
                return http::status::internal_server_error;
            }

            switch (static_cast<http::error_code>(code.value())) {
            case http::error_code::body_too_large:
                return http::status::content_too_large;
            case http::error_code::head_too_large:
            case http::error_code::too_many_headers:
                return http::status::request_header_fields_too_large;
            case http::error_code::unsupported_transfer_coding:
                return http::status::not_implemented;
            case http::error_code::unsupported_version:
                return http::status::http_version_not_supported;
            default:
                return http::status::bad_request;
            }
        }

        // RFC 9110 §5.6.7, cached per thread for the current second.
        auto date_text() -> std::string_view {
            thread_local std::chrono::sys_seconds cached{};
            thread_local std::string text;

            const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
            if (now != cached || text.empty()) {
                cached = now;
                text = std::format("{:%a, %d %b %Y %H:%M:%S} GMT", now);
            }

            return text;
        }

        // "." or "..", also spelled with %2E.
        auto is_dot_segment(std::string_view segment) -> bool {
            auto dots = 0uz;

            while (!segment.empty()) {
                if (segment.front() == '.') {
                    segment.remove_prefix(1);
                } else if (segment.size() >= 3 && segment.starts_with("%2") &&
                           core::to_ascii_lower(segment[2]) == 'e') {
                    segment.remove_prefix(3);
                } else {
                    return false;
                }

                dots++;
            }

            return dots == 1 || dots == 2;
        }

        struct target_parts {
            std::string_view path;
            std::optional<std::string_view> query;
        };

        // Origin-form, absolute-form, or `*` for OPTIONS (RFC 9112 §3.2).
        auto split_target(std::string_view method, std::string_view target) -> std::optional<target_parts> {
            if (target == "*") {
                return method == "OPTIONS" ? std::optional{target_parts{.path = target}} : std::nullopt;
            }

            if (!target.starts_with('/')) {
                const auto scheme_end = target.find("://");
                if (scheme_end == 0 || scheme_end == std::string_view::npos) {
                    return std::nullopt;
                }

                const auto path_start = target.find_first_of("/?", scheme_end + 3);
                if (path_start == std::string_view::npos) {
                    return target_parts{.path = "/"};
                }
                if (target[path_start] == '?') {
                    return target_parts{.path = "/", .query = target.substr(path_start + 1)};
                }

                target.remove_prefix(path_start);
            }

            const auto query_start = target.find('?');
            if (query_start == std::string_view::npos) {
                return target_parts{.path = target};
            }

            return target_parts{
                .path = target.substr(0, query_start),
                .query = target.substr(query_start + 1),
            };
        }

        auto write_response(http::connection<net::any_stream>& connection, const http::request_head& request,
                            http::response& response, bool closing, http::response_head& head,
                            std::vector<std::byte>& buffer) -> std::expected<void, rei::error> {
            const auto is_head = request.method == http::to_string(http::method::head);
            const auto upgrading = response.status == http::status::switching_protocols;
            const auto bodiless = upgrading || response.status == http::status::no_content ||
                                  response.status == http::status::not_modified;

            head.version = http::version::http_1_1;
            head.status = response.status;
            head.reason = {};
            head.headers.clear();

            auto has_date = false;
            for (const auto& [name, value] : response.headers) {
                const http::header field{.name = name, .value = value};

                if (core::ascii_iequals(name, "content-length") ||
                    core::ascii_iequals(name, "transfer-encoding")) {
                    continue;
                }
                if (core::ascii_iequals(name, "connection") && !upgrading) {
                    closing = closing || !h1::keeps_alive(http::version::http_1_1, std::span{&field, 1});
                    continue;
                }

                has_date = has_date || core::ascii_iequals(name, "date");
                head.headers.push_back(field);
            }
            if (!has_date && !upgrading) {
                head.headers.push_back({.name = "Date", .value = date_text()});
            }

            std::array<char, 24> length{};
            if (!bodiless) {
                auto size = response.body.size();
                if (is_head && size == 0 && !response.body.streamed()) {
                    http::response_head declared;
                    for (const auto& [name, value] : response.headers) {
                        if (core::ascii_iequals(name, "content-length") &&
                            http::find_header(declared.headers, name) != value) {
                            declared.headers.push_back({.name = name, .value = value});
                        }
                    }

                    const auto framing = h1::response_framing(declared, http::to_string(http::method::get));
                    if (framing && framing->kind == h1::body_kind::sized) {
                        size = framing->size;
                    }
                }

                if (size) {
                    const auto* const end =
                        std::to_chars(length.data(), length.data() + length.size(), *size).ptr;
                    head.headers.push_back(
                        {.name = "Content-Length", .value = std::string_view{length.data(), end}});
                } else if (request.version == http::version::http_1_1) {
                    head.headers.push_back({.name = "Transfer-Encoding", .value = "chunked"});
                } else if (!is_head) {
                    closing = true;
                }
            }

            if (closing && !upgrading) {
                head.headers.push_back({.name = "Connection", .value = "close"});
            } else if (request.version == http::version::http_1_0 && !upgrading) {
                head.headers.push_back({.name = "Connection", .value = "keep-alive"});
            }

            if (auto written = connection.write_head(head, request.method); !written) {
                return written;
            }

            if (!is_head && !bodiless) {
                if (!response.body.streamed()) {
                    if (auto written = connection.write_body(response.body.bytes()); !written) {
                        return written;
                    }
                }

                if (response.body.live() && !response.body.size()) {
                    if (auto flushed = connection.flush(); !flushed) {
                        return flushed;
                    }
                }

                while (response.body.streamed()) {
                    const auto read = detail::guarded([&] -> std::expected<std::size_t, rei::error> {
                        return response.body.read_some(buffer);
                    });
                    if (!read) {
                        return std::unexpected(read.error());
                    }
                    if (*read == 0) {
                        break;
                    }

                    if (auto written = connection.write_body(std::span{buffer}.first(*read)); !written) {
                        return written;
                    }
                }
            }

            return connection.finish();
        }

        // Gives the peer a moment to read the response before unread input makes the close a reset.
        auto linger(net::any_stream& stream, std::chrono::milliseconds wait) -> void {
            stream.set_deadline(std::nullopt);
            if (!stream.shutdown(net::shutdown_mode::send) || !stream.set_timeout(wait)) {
                return;
            }

            stream.set_deadline(http::deadline_after(linger_limit));
            std::array<std::byte, 4096> sink{};
            while (stream.receive(sink)) {
            }
        }

        auto open_stream(const http::server_options& options, net::socket socket)
            -> std::expected<net::any_stream, rei::error> {
            if (!options.tls) {
                return net::any_stream{std::move(socket)};
            }

            socket.set_deadline(options.head_timeout.transform(http::deadline_after));
            auto stream = options.tls->accept(std::move(socket));
            if (!stream) {
                return std::unexpected(stream.error());
            }

            const auto protocol = stream->application_protocol();
            if (!protocol.empty() && protocol != "http/1.1") {
                return std::unexpected(rei::error{core::make_error_code(core::error_code::not_supported),
                                                  "negotiated an application protocol other than http/1.1"});
            }

            return net::any_stream{std::move(*stream)};
        }
    } // namespace

    request::request(http::connection<net::any_stream>& connection) noexcept : m_connection(connection) {}

    auto request::_start() -> std::optional<request::refusal> {
        m_params.clear();
        m_decoded.clear();
        m_body.clear();
        m_body_buffered = false;
        m_body_error = {};
        m_body_received = 0;
        m_continue_pending = false;
        m_upgrade = nullptr;

        if (m_head.method == http::to_string(http::method::connect)) {
            return request::refusal{
                .error = rei::error{core::make_error_code(core::error_code::not_supported),
                                    "CONNECT is not supported"},
                .status = http::status::not_implemented,
            };
        }

        const auto hosts = std::ranges::count_if(m_head.headers, [](const http::header& header) -> bool {
            return core::ascii_iequals(header.name, "host");
        });
        if (hosts > 1 || (hosts == 0 && m_head.version == http::version::http_1_1)) {
            return request::refusal{
                .error = rei::error{http::make_error_code(http::error_code::bad_header),
                                    hosts == 0 ? "no Host header" : "more than one Host header"},
                .status = http::status::bad_request,
            };
        }

        const auto target = split_target(m_head.method, m_head.target);
        if (!target) {
            return request::refusal{
                .error = rei::error{http::make_error_code(http::error_code::bad_start_line),
                                    "the request target is neither a path nor a URL"},
                .status = http::status::bad_request,
            };
        }
        if (std::ranges::any_of(std::views::split(target->path, '/'), [](const auto& segment) -> bool {
                return is_dot_segment(std::string_view{segment});
            })) {
            return request::refusal{
                .error = rei::error{http::make_error_code(http::error_code::bad_start_line),
                                    "the request target has a dot segment"},
                .status = http::status::bad_request,
            };
        }

        m_path = target->path;
        m_query = target->query;

        const auto framing = h1::request_framing(m_head).value_or(h1::body_framing{});
        m_body_size = framing.kind == h1::body_kind::chunked ? std::nullopt : std::optional{framing.size};

        // RFC 9110 §10.1.1: an HTTP/1.0 server ignores 100-continue.
        const auto expect = header("expect");
        if (expect && m_head.version == http::version::http_1_1) {
            if (!core::ascii_iequals(*expect, "100-continue")) {
                return request::refusal{
                    .error = rei::error{core::make_error_code(core::error_code::not_supported),
                                        "the request expects something other than 100-continue"},
                    .status = http::status::expectation_failed,
                };
            }

            m_continue_pending = m_body_size != 0;
        }

        return std::nullopt;
    }

    // Remembers the first failure to read the body, so the server can tell when a handler passes it on.
    auto request::_fail(rei::error error) -> std::unexpected<rei::error> {
        if (!m_body_error) {
            m_body_error = error.code();
        }

        return std::unexpected(std::move(error));
    }

    auto request::read(std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
        auto filled = 0uz;
        while (filled < out.size()) {
            const auto read = read_some(out.subspan(filled));
            if (!read) {
                return std::unexpected(read.error());
            }
            if (*read == 0) {
                break;
            }

            filled += *read;
        }

        return filled;
    }

    auto request::read_some(std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
        if (m_continue_pending) {
            m_continue_pending = false;

            const http::response_head interim{.status = http::status::continue_};
            auto answered =
                m_connection.write_head(interim, m_head.method)
                    .and_then([this] -> std::expected<void, rei::error> { return m_connection.finish(); });
            if (!answered) {
                return _fail(answered.error());
            }
        }

        auto read = m_connection.read_body(out);
        if (!read) {
            return _fail(read.error());
        }

        m_body_received += *read;
        return read;
    }

    auto request::body() -> std::expected<std::span<const std::byte>, rei::error> {
        if (m_body_buffered) {
            return m_body;
        }

        const auto too_large = [this] -> std::unexpected<rei::error> {
            return _fail(rei::error{http::make_error_code(http::error_code::body_too_large),
                                    "request body exceeds max_body_size"});
        };
        if (m_body_size && m_max_body_size && *m_body_size - m_body_received > *m_max_body_size) {
            return too_large();
        }

        auto filled = 0uz;
        while (true) {
            if (filled == m_body.size()) {
                m_body.resize(std::max(m_body.size() * 2, copy_size));
            }

            const auto read = read_some(std::span{m_body}.subspan(filled));
            if (!read) {
                return std::unexpected(read.error());
            }
            if (*read == 0) {
                break;
            }

            filled += *read;
            if (m_max_body_size && filled > *m_max_body_size) {
                return too_large();
            }
        }

        m_body.resize(filled);
        m_body_buffered = true;

        return m_body;
    }

    auto request::text() -> std::expected<std::string_view, rei::error> {
        return body().transform(core::as_text);
    }

    auto request::status_of(const rei::error& error) const -> std::optional<http::status> {
        const auto from_this_request = m_body_error && m_body_error == error.code();
        return from_this_request ? error_status(error) : http::status::internal_server_error;
    }

    auto request::on_upgrade(http::upgrade_handler handler) -> void {
        m_upgrade = std::move(handler);
    }

    // Reads what the handler left of the body, so the connection can carry the next request.
    auto request::_drain() -> bool {
        // The client still waits for 100 Continue and hasn't sent the body.
        if (m_continue_pending) {
            return false;
        }
        if (m_body_size && *m_body_size - m_body_received > drain_limit) {
            return false;
        }

        std::array<std::byte, 4096> sink;
        for (auto drained = 0uz; drained <= drain_limit;) {
            const auto read = m_connection.read_body(sink);
            if (!read) {
                return false;
            }
            if (*read == 0) {
                return true;
            }

            drained += *read;
        }

        return false;
    }

    server::server(http::handler handler, http::server_options options)
        : m_handler(std::move(handler)), m_options(std::move(options)) {}

    server::~server() = default;

    auto server::_limits() const -> h1::parse_limits {
        return {
            .max_head_size = m_options.max_head_size,
            .max_headers = m_options.max_headers,
        };
    }

    auto server::_report(const http::server_error& failure) const -> void {
        const auto cut = m_cut.stop_requested() && failure.error.code() == std::errc::operation_canceled;
        if (m_options.on_error && !cut) {
            (void)detail::guarded([&] -> std::expected<void, rei::error> {
                m_options.on_error(failure);
                return {};
            });
        }
    }

    auto server::listen(const net::ip_endpoint& local) -> std::expected<net::ip_endpoint, rei::error> {
        const auto domain =
            local.address.contains(':') ? net::communication_domain::ipv6 : net::communication_domain::ipv4;

        auto socket = net::socket::make(domain, net::transport_protocol::tcp);
        if (!socket) {
            return std::unexpected(socket.error());
        }

        auto bound = socket->set_reuse_address(true)
                         .and_then([&] -> std::expected<void, rei::error> { return socket->bind(local); })
                         .and_then([&] -> std::expected<void, rei::error> { return socket->listen(); })
                         .and_then([&] -> std::expected<net::ip_endpoint, rei::error> {
                             return socket->local_endpoint();
                         });
        if (!bound) {
            return std::unexpected(bound.error());
        }

        m_listener = std::move(*socket);
        return bound;
    }

    auto server::_register() -> std::list<server::session>::iterator {
        const std::scoped_lock lock{m_mutex};
        return m_sessions.emplace(m_sessions.end());
    }

    auto server::_unregister(std::list<server::session>::iterator session) -> void {
        const std::scoped_lock lock{m_mutex};
        m_sessions.erase(session);
        m_changed.notify_all();
    }

    auto server::_spawn(net::socket socket) -> void {
        // Registered before the thread starts, so run() can't miss it while waiting for sessions to end.
        const auto session = _register();

#if defined(__cpp_exceptions)
        try {
#endif
            std::thread{[this, session, socket = std::move(socket)] mutable -> void {
                _serve(*session, std::move(socket));
                _unregister(session);
            }}.detach();
#if defined(__cpp_exceptions)
        } catch (const std::system_error& error) {
            _unregister(session);
            _report({.error = rei::error{error.code(), "failed to start a connection thread"}});
        }
#endif
    }

    auto server::serve(net::socket socket) -> void {
        const auto session = _register();
        _serve(*session, std::move(socket));
        _unregister(session);
    }

    auto server::run() -> std::expected<void, rei::error> {
        if (!m_listener.is_open()) {
            return std::unexpected(rei::error{core::make_error_code(core::error_code::invalid_argument),
                                              "run() needs a successful listen() first"});
        }
        if (auto set = m_listener.set_timeout(accept_wait); !set) {
            return set;
        }

        while (!m_stopping) {
            if (m_options.max_connections) {
                std::unique_lock lock{m_mutex};
                const auto has_room = m_changed.wait_for(lock, accept_wait, [this] -> bool {
                    return m_sessions.size() < *m_options.max_connections || m_stopping;
                });
                if (!has_room || m_stopping) {
                    continue;
                }
            }

            auto accepted = m_listener.accept();
            if (!accepted) {
                if (accepted.error().code() != net::error_code::timed_out) {
                    _report({.error = accepted.error()});
                    std::this_thread::sleep_for(accept_retry_delay);
                }

                continue;
            }

            _spawn(std::move(*accepted));
        }

        (void)m_listener.close();
        m_stop.request_stop();

        std::unique_lock lock{m_mutex};
        for (auto& session : m_sessions) {
            if (session.idle && !session.upgraded) {
                (void)session.connection->stream().socket().shutdown(net::shutdown_mode::both);
            }
        }

        const auto ended = [this] -> bool { return m_sessions.empty(); };
        if (m_options.stop_timeout &&
            !m_changed.wait_until(lock, http::deadline_after(*m_options.stop_timeout), ended)) {
            m_cut.request_stop();
        }

        m_changed.wait(lock, ended);
        return {};
    }

    auto server::run(std::stop_token stop) -> std::expected<void, rei::error> {
        const std::stop_callback stopping{std::move(stop), [this] -> void { this->stop(); }};
        return run();
    }

    auto server::_serve(server::session& session, net::socket socket) -> void {
        if (m_options.stop_timeout) {
            socket.set_stop(m_cut.get_token());
        }

        std::optional<net::ip_endpoint> peer;
        if (auto endpoint = socket.peer_endpoint()) {
            peer = std::move(*endpoint);
        }

        auto stream = open_stream(m_options, std::move(socket));
        if (!stream) {
            if (!is_peer_failure(stream.error().code())) {
                _report({.error = stream.error(), .peer = peer});
            }

            return;
        }

        auto& connection = session.connection.emplace(std::move(*stream), _limits());

        http::request request{connection};
        request.m_max_body_size = m_options.max_body_size;
        request.m_peer = peer.value_or(net::ip_endpoint{});

        http::response_head head;
        std::vector<std::byte> buffer(copy_size);
        auto head_refused = false;

        const auto answer = [&](http::response& response, bool closing) -> std::expected<void, rei::error> {
            auto written = write_response(connection, request.m_head, response, closing, head, buffer);
            if (m_options.on_response && connection.head_sent()) {
                const auto method = request.m_head.method;
                const auto target = request.m_head.target;
                (void)detail::guarded([&] -> std::expected<void, rei::error> {
                    m_options.on_response({
                        .status = response.status,
                        .peer = peer,
                        .method = method.empty() ? std::nullopt : std::optional{method},
                        .target = target.empty() ? std::nullopt : std::optional{target},
                    });
                    return {};
                });
            }

            return written;
        };
        const auto report_answered = [&](const rei::error& error, http::status status) -> void {
            _report({
                .error = error,
                .peer = peer,
                .status = connection.head_sent() ? std::optional{status} : std::nullopt,
            });
        };
        const auto refuse = [&](const rei::error& error, http::status status) -> void {
            http::response response{.status = status};
            (void)answer(response, true);
            report_answered(error, status);
        };

        while (true) {
            {
                const std::scoped_lock lock{m_mutex};
                if (m_stopping) {
                    break;
                }

                session.idle = true;
            }

            connection.deadline(m_options.head_timeout.transform(http::deadline_after));
            (void)connection.timeout(std::nullopt);
            request.m_head.method = {};
            request.m_head.target = {};
            const auto received = connection.read_head(request.m_head);

            {
                const std::scoped_lock lock{m_mutex};
                session.idle = false;
            }

            if (!received) {
                if (is_http_error(received.error().code())) {
                    head_refused = true;
                    refuse(received.error(), *error_status(received.error()));
                } else if (!is_peer_failure(received.error().code())) {
                    _report({.error = received.error(), .peer = peer});
                }

                break;
            }

            connection.deadline(std::nullopt);
            if (auto limited = connection.timeout(m_options.io_timeout); !limited) {
                _report({.error = limited.error(), .peer = peer});
                break;
            }

            if (const auto refused = request._start()) {
                refuse(refused->error, refused->status);
                break;
            }

            auto closing = !h1::keeps_alive(request.m_head.version, request.m_head.headers);

            auto result = detail::guarded(
                [&] -> std::expected<http::response, rei::error> { return m_handler(request); });
            const auto upgrading =
                result && result->status == http::status::switching_protocols && request.m_upgrade;
            if (result && std::to_underlying(result->status) < 200 && !upgrading) {
                result = std::unexpected(rei::error{core::make_error_code(core::error_code::invalid_argument),
                                                    "a handler returned an interim status"});
            }

            http::response response;
            if (result) {
                response = std::move(*result);
            } else {
                const auto status = request.status_of(result.error());
                if (!status) {
                    break;
                }

                // A failed body read leaves the connection in an unknown state.
                closing = closing || *status != http::status::internal_server_error;
                response = http::response{.status = *status};
            }

            // A stop() during the handler only shows now.
            closing = closing || m_stopping || !request._drain();

            const auto written = answer(response, closing);
            if (!result && response.status != http::status::request_timeout) {
                report_answered(result.error(), response.status);
            }
            if (!written) {
                if (is_peer_failure(written.error().code())) {
                    break;
                }

                if (connection.head_sent()) {
                    report_answered(written.error(), response.status);
                } else {
                    refuse(written.error(), http::status::internal_server_error);
                }

                break;
            }

            if (upgrading) {
                auto handler = std::move(request.m_upgrade);
                auto released = std::move(connection).release();
                {
                    const std::scoped_lock lock{m_mutex};
                    session.upgraded = true;
                    session.connection.reset();
                }

                auto ran = detail::guarded([&] -> std::expected<void, rei::error> {
                    return handler({
                        .stream = std::move(released.stream),
                        .buffered = std::move(released.buffered),
                        .stop = m_stop.get_token(),
                    });
                });
                if (!ran && !is_peer_failure(ran.error().code())) {
                    _report({.error = ran.error(), .peer = peer, .status = response.status});
                }

                return;
            }

            if (closing || !connection.reusable()) {
                break;
            }
        }

        const auto unread = head_refused || connection.body_pending();
        linger(connection.stream(), unread ? unread_linger_wait : linger_wait);
    }
} // namespace rei::net::http
