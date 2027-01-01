#pragma once

#include <chrono>
#include <cstddef>
#include <expected>
#include <optional>
#include <span>
#include <stop_token>
#include <utility>

#include "rei/net/backend/socket.hpp"
#include "rei/net/endpoint.hpp"
#include "rei/net/error_code.hpp"
#include "rei/net/stream.hpp"
#include "rei/net/transport.hpp"

namespace rei::net {
    class socket {
      private:
        backend::socket_backend m_backend;

        explicit socket(backend::socket_backend backend) noexcept : m_backend(std::move(backend)) {}

      public:
        socket() = default;
        socket(const socket&) = delete;
        auto operator=(const socket&) -> socket& = delete;
        socket(socket&&) noexcept = default;
        auto operator=(socket&&) noexcept -> socket& = default;

        [[nodiscard]] static auto make(net::communication_domain domain, net::transport_protocol protocol)
            -> std::expected<net::socket, rei::error> {
            auto result = backend::socket_backend::make(domain, protocol);
            if (!result) {
                return std::unexpected(result.error());
            }

            return socket{std::move(*result)};
        }

        // For aliasing purposes
        template <net::communication_domain Domain, net::transport_protocol Protocol>
        [[nodiscard]] static auto make() -> std::expected<net::socket, rei::error> {
            return socket::make(Domain, Protocol);
        }

        [[nodiscard]] auto is_open() const noexcept -> bool { return m_backend.is_open(); }

        [[nodiscard]] auto native_handle() const noexcept -> backend::native_handle {
            return m_backend.native_handle();
        }

        [[nodiscard]] auto domain() const noexcept -> net::communication_domain { return m_backend.domain(); }
        [[nodiscard]] auto protocol() const noexcept -> net::transport_protocol {
            return m_backend.protocol();
        }

        [[nodiscard]] auto timeout() const noexcept -> std::optional<std::chrono::milliseconds> {
            return m_backend.timeout();
        }

        [[nodiscard]] auto deadline() const noexcept -> std::optional<std::chrono::steady_clock::time_point> {
            return m_backend.deadline();
        }

        // Whether a receive would return at once: with data, with the end of the stream or with an error.
        [[nodiscard]] auto readable() const noexcept -> bool { return m_backend.readable(); }

        [[nodiscard]] auto wait_end() const
            -> std::expected<std::optional<std::chrono::steady_clock::time_point>, rei::error> {
            return m_backend.wait_end();
        }

        [[nodiscard]] auto wait_readable(std::optional<std::chrono::steady_clock::time_point> until) const
            -> std::expected<void, rei::error> {
            return m_backend.wait_readable(until);
        }

        [[nodiscard]] auto wait_writable(std::optional<std::chrono::steady_clock::time_point> until) const
            -> std::expected<void, rei::error> {
            return m_backend.wait_writable(until);
        }

        [[nodiscard]] auto close() -> std::expected<void, rei::error> { return m_backend.close(); }

        [[nodiscard]] auto connect(const net::ip_endpoint& remote) -> std::expected<void, rei::error> {
            return m_backend.connect(remote);
        }

        [[nodiscard]] auto bind(const net::ip_endpoint& local) -> std::expected<void, rei::error> {
            return m_backend.bind(local);
        }

        [[nodiscard]] auto listen(std::int32_t backlog = 128) -> std::expected<void, rei::error> {
            return m_backend.listen(backlog);
        }

        [[nodiscard]] auto accept() -> std::expected<net::socket, rei::error> {
            auto result = m_backend.accept();
            if (!result) {
                return std::unexpected(result.error());
            }

            return socket{std::move(*result)};
        }

        [[nodiscard]] auto send(std::span<const std::byte> data) -> std::expected<std::size_t, rei::error> {
            return m_backend.send(data);
        }

        [[nodiscard]] auto send(std::span<const std::byte> data, std::chrono::steady_clock::time_point until)
            -> std::expected<std::size_t, rei::error> {
            return m_backend.send(data, until);
        }

        [[nodiscard]] auto receive(std::span<std::byte> buffer) -> std::expected<std::size_t, rei::error> {
            return m_backend.receive(buffer);
        }

        [[nodiscard]] auto send_to(std::span<const std::byte> data, const net::ip_endpoint& remote)
            -> std::expected<std::size_t, rei::error> {
            return m_backend.send_to(data, remote);
        }

        [[nodiscard]] auto receive_from(std::span<std::byte> buffer)
            -> std::expected<net::datagram_result, rei::error> {
            return m_backend.receive_from(buffer);
        }

        [[nodiscard]] auto shutdown(net::shutdown_mode mode = net::shutdown_mode::both)
            -> std::expected<void, rei::error> {
            return m_backend.shutdown(mode);
        }

        [[nodiscard]] auto local_endpoint() const -> std::expected<net::ip_endpoint, rei::error> {
            return m_backend.local_endpoint();
        }

        [[nodiscard]] auto peer_endpoint() const -> std::expected<net::ip_endpoint, rei::error> {
            return m_backend.peer_endpoint();
        }

        [[nodiscard]] auto set_non_blocking(bool enabled) -> std::expected<void, rei::error> {
            return m_backend.set_non_blocking(enabled);
        }

        [[nodiscard]] auto set_reuse_address(bool enabled) -> std::expected<void, rei::error> {
            return m_backend.set_reuse_address(enabled);
        }

        // Sends small writes at once instead of holding them back for the peer's ACK (TCP_NODELAY).
        [[nodiscard]] auto set_no_delay(bool enabled) -> std::expected<void, rei::error> {
            return m_backend.set_no_delay(enabled);
        }

        // Affects connect, accept, send and receive calls on a blocking socket; std::nullopt waits
        // indefinitely.
        [[nodiscard]] auto set_timeout(std::optional<std::chrono::milliseconds> timeout)
            -> std::expected<void, rei::error> {
            return m_backend.set_timeout(timeout);
        }

        auto set_deadline(std::optional<std::chrono::steady_clock::time_point> deadline) noexcept -> void {
            m_backend.set_deadline(deadline);
        }

        auto set_stop(std::stop_token stop) noexcept -> void { m_backend.set_stop(std::move(stop)); }
    };

    static_assert(net::stream<net::socket>);

    [[nodiscard]] inline auto
    resolve(const net::ip_endpoint& endpoint, net::communication_domain domain,
            net::transport_protocol protocol,
            std::optional<std::chrono::steady_clock::time_point> until = std::nullopt,
            const std::stop_token& stop = {}) -> std::expected<net::ip_endpoint, rei::error> {
        return backend::resolve(endpoint, domain, protocol, until, stop);
    }
} // namespace rei::net
