#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/net/any_stream.hpp"
#include "rei/net/endpoint.hpp"
#include "rei/net/http.hpp"
#include "rei/net/http/connection.hpp"
#include "rei/net/http/h1.hpp"
#include "rei/net/socket.hpp"
#include "rei/net/tls.hpp"

namespace rei::net::http {
    struct upgrade {
        net::any_stream stream;
        std::vector<std::byte> buffered;
        std::stop_token stop;
    };

    using upgrade_handler = std::function<auto(http::upgrade upgrade)->std::expected<void, rei::error>>;

    // A request as a handler sees it. The views point into the connection's buffer and are valid for
    // the handler's call.
    class request {
      private:
        friend class server;
        friend class router;

        struct refusal {
            rei::error error;
            http::status status{};
        };

        http::request_head m_head;
        std::string_view m_path;
        std::optional<std::string_view> m_query;
        std::vector<std::pair<std::string_view, std::string_view>> m_params;
        std::string m_decoded;
        net::ip_endpoint m_peer;

        http::connection<net::any_stream>& m_connection;
        std::optional<std::uint64_t> m_max_body_size;
        std::optional<std::uint64_t> m_body_size;
        std::uint64_t m_body_received{};
        std::vector<std::byte> m_body;
        bool m_body_buffered{};
        std::error_code m_body_error;
        bool m_continue_pending{};
        http::upgrade_handler m_upgrade;

        explicit request(http::connection<net::any_stream>& connection) noexcept;

        auto _start() -> std::optional<request::refusal>;
        auto _fail(rei::error error) -> std::unexpected<rei::error>;
        auto _drain() -> bool;

      public:
        request(const request&) = delete;
        auto operator=(const request&) -> request& = delete;

        [[nodiscard]] auto head() const noexcept -> const http::request_head& { return m_head; }
        [[nodiscard]] auto path() const noexcept -> std::string_view { return m_path; }
        [[nodiscard]] auto query() const noexcept -> std::optional<std::string_view> { return m_query; }
        [[nodiscard]] auto header(std::string_view name) const noexcept -> std::optional<std::string_view> {
            return http::find_header(m_head.headers, name);
        }

        // Percent-decoded. Empty when the matched route has no wildcard called `name`.
        [[nodiscard]] auto param(std::string_view name) const noexcept -> std::string_view;
        [[nodiscard]] auto peer() const noexcept -> const net::ip_endpoint& { return m_peer; }

        // Both answer `Expect: 100-continue` first.
        [[nodiscard]] auto read(std::span<std::byte> out) -> std::expected<std::size_t, rei::error>;
        [[nodiscard]] auto read_some(std::span<std::byte> out) -> std::expected<std::size_t, rei::error>;

        // Both read the rest of the body, and fail with http::error_code::body_too_large beyond
        // server_options::max_body_size.
        [[nodiscard]] auto body() -> std::expected<std::span<const std::byte>, rei::error>;
        [[nodiscard]] auto text() -> std::expected<std::string_view, rei::error>;

        [[nodiscard]] auto status_of(const rei::error& error) const -> std::optional<http::status>;

        auto on_upgrade(http::upgrade_handler handler) -> void;
    };

    using handler = std::function<auto(http::request&)->std::expected<http::response, rei::error>>;

    namespace detail {
        enum class segment_kind : std::uint8_t {
            literal,
            param,
            rest,
        };

        struct route_segment {
            detail::segment_kind kind{};
            std::string text; // the literal, or the wildcard's name
        };

        struct route {
            std::string method;
            std::vector<detail::route_segment> segments;
            http::handler handler;
        };
    } // namespace detail

    class router {
      private:
        std::vector<detail::route> m_routes;

      public:
        // "[METHOD ]/path", where {name} matches one segment and a final {name...} the rest. Among the
        // routes that match a request, the first literal segment from the left wins.
        [[nodiscard]] auto route(std::string_view pattern, http::handler handler)
            -> std::expected<void, rei::error>;

        [[nodiscard]] auto operator()(http::request& request) const
            -> std::expected<http::response, rei::error>;
    };

    struct server_error {
        rei::error error;
        std::optional<net::ip_endpoint> peer{};
        std::optional<http::status> status{};
    };

    struct server_response {
        http::status status{};
        std::optional<net::ip_endpoint> peer{};
        std::optional<std::string_view> method{};
        std::optional<std::string_view> target{};
    };

    struct server_options {
        // std::nullopt lifts a limit.
        std::optional<std::size_t> max_head_size{128uz * 1024};
        std::optional<std::size_t> max_headers{256};
        std::optional<std::uint64_t> max_body_size{1024uz * 1024 * 1024};
        // std::nullopt waits for as long as it takes.
        std::optional<std::chrono::milliseconds> head_timeout{std::chrono::seconds{30}};
        std::optional<std::chrono::milliseconds> io_timeout{std::chrono::seconds{60}};
        std::optional<std::chrono::milliseconds> stop_timeout{};
        std::optional<std::size_t> max_connections{};

        // Called from connection threads, possibly at the same time.
        std::function<auto(const http::server_error&)->void> on_error{};
        std::function<auto(const http::server_response&)->void> on_response{};

        std::optional<tls::acceptor> tls{};
    };

    class server {
      private:
        struct session;

        http::handler m_handler;
        http::server_options m_options;
        net::socket m_listener;
        std::atomic<bool> m_stopping{false};
        std::stop_source m_stop;
        std::stop_source m_cut;
        std::mutex m_mutex;
        std::condition_variable m_changed;
        std::list<server::session> m_sessions;

        auto _serve(server::session& session, net::socket socket) -> void;
        auto _spawn(net::socket socket) -> void;
        auto _register() -> std::list<server::session>::iterator;
        auto _unregister(std::list<server::session>::iterator session) -> void;
        [[nodiscard]] auto _limits() const -> h1::parse_limits;
        auto _report(const http::server_error& failure) const -> void;

      public:
        explicit server(http::handler handler, http::server_options options = {});
        ~server();

        // Returns the bound endpoint, so port 0 works.
        [[nodiscard]] auto listen(const net::ip_endpoint& local)
            -> std::expected<net::ip_endpoint, rei::error>;

        // Serves each connection on its own thread until stop(), then waits for them to finish.
        [[nodiscard]] auto run() -> std::expected<void, rei::error>;
        [[nodiscard]] auto run(std::stop_token stop) -> std::expected<void, rei::error>;

        // Only sets a flag, so a signal handler may call it. run() then closes the idle connections.
        auto stop() noexcept -> void { m_stopping = true; }

        // Serves one connection on the calling thread.
        auto serve(net::socket socket) -> void;
    };
} // namespace rei::net::http
