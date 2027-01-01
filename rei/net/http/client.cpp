#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <source_location>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "rei/core/ascii.hpp"
#include "rei/core/error.hpp"
#include "rei/core/error_code.hpp"
#include "rei/core/url.hpp"
#include "rei/crypto/compression.hpp"
#include "rei/crypto/error_code.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/client.hpp"
#include "rei/net/http/connection.hpp"
#include "rei/net/http/dial.hpp"
#include "rei/net/http/error_code.hpp"
#include "rei/net/http/h1.hpp"
#include "rei/net/tls.hpp"
#include "rei/net/tls/error_code.hpp"

namespace rei::net::http::detail {
    struct pool {
        struct idle_connection {
            http::connection<net::any_stream> connection;
            std::chrono::steady_clock::time_point since;
        };

        std::mutex mutex;
        std::map<std::string, std::vector<idle_connection>, std::less<>> idle;
        std::optional<tls::connector> connector;
    };
} // namespace rei::net::http::detail

namespace rei::net::http {
    namespace {
        using deadline_type = std::optional<std::chrono::steady_clock::time_point>;

        constexpr auto copy_size = 16uz * 1024;
        constexpr auto send_size = 256uz * 1024;
        constexpr auto compressed_piece_size = 1uz * 1024;
        constexpr auto interim_limit = 100uz;

        auto failure(std::error_code code, std::string detail,
                     std::source_location location = std::source_location::current())
            -> std::unexpected<rei::error> {
            return std::unexpected(rei::error{code, std::move(detail), location});
        }

        auto connector_for(const http::client_options& options, detail::pool& pool)
            -> std::expected<tls::connector, rei::error> {
            if (options.tls) {
                return *options.tls;
            }

            const std::scoped_lock lock{pool.mutex};
            if (!pool.connector) {
                auto made = detail::default_connector();
                if (!made) {
                    return std::unexpected(made.error());
                }

                pool.connector = std::move(*made);
            }

            return *pool.connector;
        }

        auto take_idle(detail::pool& pool, std::string_view origin,
                       std::optional<std::chrono::milliseconds> idle_timeout)
            -> std::optional<http::connection<net::any_stream>> {
            const std::scoped_lock lock{pool.mutex};

            // Every origin is swept, or connections to one that is never asked for again would stay open.
            const auto now = std::chrono::steady_clock::now();
            std::erase_if(pool.idle, [&](auto& entry) -> bool {
                std::erase_if(entry.second, [&](const detail::pool::idle_connection& idle) -> bool {
                    return idle_timeout &&
                           std::chrono::ceil<std::chrono::milliseconds>(now - idle.since) > *idle_timeout;
                });

                return entry.second.empty();
            });

            const auto found = pool.idle.find(origin);
            if (found == pool.idle.end()) {
                return std::nullopt;
            }

            auto& idle = found->second;
            while (!idle.empty()) {
                auto connection = std::move(idle.back().connection);
                idle.pop_back();

                if (!connection.stale()) {
                    return connection;
                }
            }

            return std::nullopt;
        }

        // Holds a connection while a response body streams from it.
        struct lease {
            std::shared_ptr<detail::pool> pool;
            std::string origin;
            std::size_t max_idle{};
            std::optional<http::connection<net::any_stream>> connection;

            auto release() -> void {
                if (connection && connection->reusable() && max_idle > 0) {
                    const std::scoped_lock lock{pool->mutex};

                    auto& idle = pool->idle[origin];
                    if (idle.size() == max_idle) {
                        idle.erase(idle.begin());
                    }

                    idle.push_back(
                        {.connection = std::move(*connection), .since = std::chrono::steady_clock::now()});
                }

                connection.reset();
            }
        };

        auto is_idempotent(std::string_view method) -> bool {
            return method == "GET" || method == "HEAD" || method == "OPTIONS" || method == "TRACE" ||
                   method == "PUT" || method == "DELETE";
        }

        auto is_framing_field(std::string_view name) -> bool {
            return core::ascii_iequals(name, "content-length") ||
                   core::ascii_iequals(name, "transfer-encoding");
        }

        auto write_request_head(http::connection<net::any_stream>& connection,
                                const detail::destination& where, const http::client_request& request)
            -> std::expected<void, rei::error> {
            http::request_head head{.method = request.method, .target = where.target};
            auto has_host = false;

            for (const auto& [name, value] : request.headers) {
                if (!is_framing_field(name)) {
                    has_host = has_host || core::ascii_iequals(name, "host");
                    head.headers.push_back({.name = name, .value = value});
                }
            }
            if (!has_host) {
                head.headers.push_back({.name = "Host", .value = where.host});
            }

            // RFC 9110 §8.6: no Content-Length on an empty body that the method doesn't expect.
            std::array<char, 24> length{};
            if (const auto size = request.body.size()) {
                if (*size > 0 || request.method == "POST" || request.method == "PUT" ||
                    request.method == "PATCH") {
                    const auto* const end =
                        std::to_chars(length.data(), length.data() + length.size(), *size).ptr;
                    head.headers.push_back(
                        {.name = "Content-Length", .value = std::string_view{length.data(), end}});
                }
            } else {
                head.headers.push_back({.name = "Transfer-Encoding", .value = "chunked"});
            }

            return connection.write_head(head);
        }

        auto send_and_receive_head(http::connection<net::any_stream>& connection,
                                   const detail::destination& where, http::client_request& request,
                                   bool may_retry) -> std::expected<http::response_head, rei::error> {
            std::optional<http::response_head> answer;
            auto interim = 0uz;

            const auto read_answer = [&] -> std::expected<void, rei::error> {
                http::response_head head;
                if (auto received = connection.read_head(head, request.method); !received) {
                    return received;
                }

                if (head.status == http::status::switching_protocols) {
                    return failure(core::make_error_code(core::error_code::not_supported),
                                   "protocol upgrades aren't supported");
                }
                if (std::to_underlying(head.status) >= 200) {
                    answer = std::move(head);
                } else if (interim++ == interim_limit) {
                    return failure(http::make_error_code(http::error_code::head_too_large),
                                   "too many interim responses");
                }

                return {};
            };

            const auto streamed = request.body.streamed();
            std::vector<std::byte> buffer(streamed ? copy_size : 0uz);
            auto unsent = request.body.bytes();

            auto sent = write_request_head(connection, where, request);
            for (auto first = true, last = false; sent && !last; first = false) {
                auto block = unsent.first(std::min(unsent.size(), send_size));
                unsent = unsent.subspan(block.size());
                last = unsent.empty();

                if (streamed) {
                    const auto read = request.body.read(buffer);
                    if (!read) {
                        return std::unexpected(read.error());
                    }

                    block = std::span{buffer}.first(*read);
                    last = *read < buffer.size();
                }

                while (!first && !answer && connection.stale()) {
                    const auto& stream = connection.stream();
                    if (stream.readable() && !stream.wait_readable(std::chrono::steady_clock::now())) {
                        break;
                    }

                    if (auto received = read_answer(); !received) {
                        return std::unexpected(received.error());
                    }
                }
                if (answer && std::to_underlying(answer->status) >= 400) {
                    break;
                }

                sent = connection.write_body(block);
                if (sent && last) {
                    sent = connection.finish();
                }
            }

            if (!sent) {
                const auto closed = sent.error().code() == net::error_code::connection_closed;
                if (!closed || (!answer && (may_retry || !connection.stale()))) {
                    return std::unexpected(sent.error());
                }
            }

            while (!answer) {
                if (const auto received = read_answer(); !received) {
                    return std::unexpected(sent ? received.error() : sent.error());
                }
            }

            return std::move(*answer);
        }

        struct exchange {
            std::shared_ptr<lease> held;
            http::response response;
            h1::body_framing framing;
        };

        // Sends the request and reads the response head. A pooled connection the server has closed in the
        // meantime gets one retry on a new connection, when that is safe (RFC 9110 §9.2.2).
        auto perform(const http::client_options& options, const std::shared_ptr<detail::pool>& pool,
                     const detail::destination& where, http::client_request& request, deadline_type deadline)
            -> std::expected<exchange, rei::error> {
            const h1::parse_limits limits{
                .max_head_size = options.max_head_size,
                .max_headers = options.max_headers,
            };
            const auto retryable = is_idempotent(request.method) && !request.body.streamed();

            for (auto fresh = false;; fresh = true) {
                auto held = std::make_shared<lease>(lease{
                    .pool = pool,
                    .origin = where.origin,
                    .max_idle = options.max_idle_per_host,
                    .connection = fresh ? std::nullopt : take_idle(*pool, where.origin, options.idle_timeout),
                });

                const auto reused = held->connection.has_value();
                if (!reused) {
                    auto connect_deadline = options.connect_timeout.transform(http::deadline_after);
                    if (deadline && (!connect_deadline || *deadline < *connect_deadline)) {
                        connect_deadline = deadline;
                    }

                    auto stream = detail::open_stream(where, connect_deadline, request.stop,
                                                      [&] -> std::expected<tls::connector, rei::error> {
                                                          return connector_for(options, *pool);
                                                      });
                    if (!stream) {
                        return std::unexpected(stream.error());
                    }

                    held->connection.emplace(std::move(*stream), limits);
                }

                auto& connection = *held->connection;
                connection.deadline(deadline);
                connection.stream().socket().set_stop(request.stop);
                if (auto limited = connection.timeout(options.io_timeout); !limited) {
                    return std::unexpected(limited.error());
                }

                const auto may_retry = reused && retryable;
                const auto head = send_and_receive_head(connection, where, request, may_retry);
                if (!head) {
                    const auto code = head.error().code();
                    if (may_retry &&
                        (code == net::error_code::connection_closed || code == tls::error_code::truncated)) {
                        continue;
                    }

                    return std::unexpected(head.error());
                }

                exchange result{
                    .held = std::move(held),
                    .response = {.status = head->status},
                    .framing = h1::response_framing(*head, request.method).value_or(h1::body_framing{}),
                };
                for (const auto& field : head->headers) {
                    result.response.headers.add(field.name, field.value);
                }

                return result;
            }
        }

        auto is_redirect(http::status status) -> bool {
            return status == http::status::moved_permanently || status == http::status::found ||
                   status == http::status::see_other || status == http::status::temporary_redirect ||
                   status == http::status::permanent_redirect;
        }

        // Rewrites `request` for the next hop the way fetch does. False when it can't be sent again.
        auto redirect(http::client_request& request, http::status status, const core::url& from,
                      const core::url& next) -> bool {
            const auto to_get =
                (status == http::status::see_other && request.method != "HEAD") ||
                ((status == http::status::moved_permanently || status == http::status::found) &&
                 request.method == "POST");
            if (!to_get && request.body.streamed()) {
                return false;
            }

            if (to_get) {
                request.method = "GET";
                request.body = {};
                for (const auto* const name :
                     {"Content-Type", "Content-Encoding", "Content-Language", "Content-Location"}) {
                    request.headers.remove(name);
                }
            }

            if (from.scheme() != next.scheme() || from.host() != next.host() || from.port() != next.port()) {
                for (const auto* const name : {"Authorization", "Cookie", "Host", "Proxy-Authorization"}) {
                    request.headers.remove(name);
                }
            }

            request.url = next.serialize();
            return true;
        }

        auto streamed_body(std::shared_ptr<lease> held, h1::body_framing framing) -> http::body {
            const auto size =
                framing.kind == h1::body_kind::sized ? std::optional{framing.size} : std::nullopt;

            auto reader =
                [held = std::move(held)](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                auto filled = 0uz;
                while (held->connection && filled < out.size()) {
                    const auto read = held->connection->read_body(out.subspan(filled));
                    if (!read) {
                        held->connection.reset();
                        return std::unexpected(read.error());
                    }
                    if (*read == 0) {
                        held->release();
                    }

                    filled += *read;
                }

                return filled;
            };

            return http::body{std::move(reader), size};
        }

        auto is_gzip(const http::headers& headers) -> bool {
            auto codings = 0uz;
            auto gzip = false;
            for (const auto& [name, value] : headers) {
                if (core::ascii_iequals(name, "content-encoding")) {
                    codings++;
                    gzip = core::ascii_iequals(value, "gzip") || core::ascii_iequals(value, "x-gzip");
                }
            }

            return codings == 1 && gzip;
        }

        struct gzip_source {
            std::shared_ptr<lease> held;
            crypto::decompressor<crypto::compression_format::gzip> decompressor;
            std::vector<std::byte> decompressed{};
            std::size_t taken{};
            bool complete{true};
        };

        auto decompress_next(gzip_source& source) -> std::expected<void, rei::error> {
            source.decompressed.clear();
            source.taken = 0;

            std::array<std::byte, compressed_piece_size> piece{};
            const auto read = source.held->connection->read_body(piece);
            if (!read) {
                source.held->connection.reset();
                return std::unexpected(read.error());
            }
            if (*read == 0) {
                source.held->release();
                if (!source.complete) {
                    return failure(crypto::make_error_code(crypto::error_code::truncated_data),
                                   "the response body ends inside its gzip stream");
                }

                return {};
            }

            const auto complete = source.decompressor.decompress_chunk(std::span{piece}.first(*read),
                                                                       source.decompressed, std::nullopt);
            if (!complete) {
                source.held->connection.reset();
                return std::unexpected(complete.error());
            }

            source.complete = *complete;
            return {};
        }

        auto decompressed_body(std::shared_ptr<lease> held) -> std::expected<http::body, rei::error> {
            auto decompressor = crypto::decompressor<crypto::compression_format::gzip>::make();
            if (!decompressor) {
                return std::unexpected(decompressor.error());
            }

            auto source = std::make_shared<gzip_source>(
                gzip_source{.held = std::move(held), .decompressor = std::move(*decompressor)});

            return http::body{
                [source =
                     std::move(source)](std::span<std::byte> out) -> std::expected<std::size_t, rei::error> {
                    auto filled = 0uz;
                    while (filled < out.size()) {
                        const auto ready = std::span{source->decompressed}.subspan(source->taken);
                        if (ready.empty()) {
                            if (!source->held->connection) {
                                break;
                            }
                            if (auto next = decompress_next(*source); !next) {
                                return std::unexpected(next.error());
                            }

                            continue;
                        }

                        const auto part = ready.first(std::min(ready.size(), out.size() - filled));
                        std::ranges::copy(part, out.subspan(filled).begin());
                        source->taken += part.size();
                        filled += part.size();
                    }

                    return filled;
                },
            };
        }
    } // namespace

    client::client(http::client_options options)
        : m_options(std::move(options)), m_pool(std::make_shared<detail::pool>()) {}

    auto client::_open(http::client_request request, bool deadline_covers_body)
        -> std::expected<http::response, rei::error> {
        const auto timeout = request.timeout ? request.timeout : m_options.timeout;
        const auto deadline = timeout.transform(http::deadline_after);

        // Merged up front, so a redirect drops a default field the same way as one of the request's own.
        const auto own = request.headers;
        for (const auto& [name, value] : m_options.headers) {
            if (!own.find(name)) {
                request.headers.add(name, value);
            }
        }

        const auto may_decompress = m_options.accept_compressed && request.method != "HEAD" &&
                                    !request.headers.find("Accept-Encoding") &&
                                    !request.headers.find("Range");
        if (may_decompress) {
            request.headers.add("Accept-Encoding", "gzip");
        }

        for (auto redirects = 0u;; redirects++) {
            auto where = detail::locate(request.url);
            if (!where) {
                return std::unexpected(where.error());
            }

            auto performed = perform(m_options, m_pool, *where, request, deadline);
            if (!performed) {
                return std::unexpected(performed.error());
            }

            auto& [held, response, framing] = *performed;

            const auto location = response.headers.find("Location");
            if (m_options.max_redirects > 0 && is_redirect(response.status) && location) {
                if (redirects == m_options.max_redirects) {
                    return failure(http::make_error_code(http::error_code::too_many_redirects),
                                   "too many redirects");
                }

                auto next = core::url::make(*location, where->url);
                if (!next) {
                    return std::unexpected(next.error());
                }
                if (redirect(request, response.status, where->url, *next)) {
                    continue;
                }
            }

            if (!deadline_covers_body) {
                held->connection->deadline(std::nullopt);
            }

            if (framing.kind == h1::body_kind::none ||
                (framing.kind == h1::body_kind::sized && framing.size == 0)) {
                held->release();
            } else if (may_decompress && is_gzip(response.headers)) {
                auto body = decompressed_body(std::move(held));
                if (!body) {
                    return std::unexpected(body.error());
                }

                response.body = std::move(*body);
                response.headers.remove("Content-Encoding");
                response.headers.remove("Content-Length");
            } else {
                response.body = streamed_body(std::move(held), framing);
            }

            return std::move(response);
        }
    }

    auto client::send(http::client_request request) -> std::expected<http::response, rei::error> {
        auto response = _open(std::move(request), true);
        if (!response || !response->body.streamed()) {
            return response;
        }

        const auto limit = m_options.max_body_size;
        const auto size = response->body.size();
        if (limit && size && *size > *limit) {
            return failure(http::make_error_code(http::error_code::body_too_large),
                           "response body exceeds max_body_size");
        }

        std::vector<std::byte> bytes;
        auto filled = 0uz;
        while (true) {
            if (filled == bytes.size()) {
                // The size a server declares is trusted up to the limit. Without one, the buffer only
                // grows with what has arrived.
                const auto initial = limit && size ? static_cast<std::size_t>(*size) + 1 : copy_size;
                bytes.resize(std::max(bytes.size() * 2, initial));
            }

            auto out = std::span{bytes}.subspan(filled);
            if (const auto room = limit ? *limit - filled : out.size(); room < out.size()) {
                out = out.first(static_cast<std::size_t>(room) + 1);
            }

            const auto read = response->body.read(out);
            if (!read) {
                return std::unexpected(read.error());
            }

            filled += *read;
            if (limit && filled > *limit) {
                return failure(http::make_error_code(http::error_code::body_too_large),
                               "response body exceeds max_body_size");
            }
            if (*read < out.size()) {
                break;
            }
        }

        bytes.resize(filled);
        response->body = http::body{std::move(bytes)};

        return response;
    }

    auto client::stream(http::client_request request) -> std::expected<http::response, rei::error> {
        return _open(std::move(request), false);
    }
} // namespace rei::net::http
