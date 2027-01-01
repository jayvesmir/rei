#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include "magic_enum/magic_enum.hpp"

#include "rei/net/backend/lookup.hpp"
#include "rei/net/backend/socket.hpp"
#include "rei/net/error_code.hpp"

namespace rei::net::backend::detail {
    namespace {
        class address_error_category final : public std::error_category {
          private:
          public:
            [[nodiscard]] auto name() const noexcept -> const char* override { return "rei.net.address"; }
            [[nodiscard]] auto message(int code) const -> std::string override {
                return ::gai_strerror(code);
            }

            [[nodiscard]] auto default_error_condition(int code) const noexcept
                -> std::error_condition override {
                switch (code) {
                case EAI_AGAIN:
                    return std::make_error_condition(std::errc::resource_unavailable_try_again);
                case EAI_MEMORY:
                    return std::make_error_condition(std::errc::not_enough_memory);
                case EAI_FAMILY:
                    return std::make_error_condition(std::errc::address_family_not_supported);
                default:
                    return {code, *this};
                }
            }
        };

        struct socket_address {
            sockaddr_storage storage{};
            socklen_t size{};
        };

        // Report EPIPE instead of raising SIGPIPE when the peer has closed the connection.
#ifdef MSG_NOSIGNAL
        constexpr int send_flags = MSG_NOSIGNAL;
#else
        constexpr int send_flags = 0;
#endif

#if defined(__APPLE__)
        // macOS ignores MSG_DONTWAIT when it sends, so a send that may only wait for a time needs a socket
        // that doesn't block in the kernel.
        constexpr auto always_non_blocking = true;
#else
        constexpr auto always_non_blocking = false;
#endif

        auto errno_code() -> std::error_code {
            return {errno, std::generic_category()};
        }

        auto transfer_error_code() -> std::error_code {
            if (errno == ECONNRESET || errno == EPIPE) {
                return net::make_error_code(net::error_code::connection_closed);
            }

            return detail::errno_code();
        }

        constexpr std::chrono::milliseconds longest_poll{std::numeric_limits<int>::max()};
        constexpr std::chrono::milliseconds stop_slice{250};

        auto should_retry(bool waiting) -> bool {
            return errno == EINTR || (waiting && (errno == EAGAIN || errno == EWOULDBLOCK));
        }

        auto wait_until(backend::native_handle descriptor, short events,
                        std::optional<std::chrono::steady_clock::time_point> until,
                        const std::stop_token& stop) -> std::expected<void, rei::error> {
            pollfd target{.fd = descriptor, .events = events, .revents = 0};
            while (true) {
                if (stop.stop_requested()) {
                    return std::unexpected(rei::error{std::make_error_code(std::errc::operation_canceled),
                                                      "a stop was requested"});
                }

                const auto longest = stop.stop_possible() ? detail::stop_slice : detail::longest_poll;
                auto remaining = std::chrono::milliseconds::max();
                if (until) {
                    remaining = std::chrono::ceil<std::chrono::milliseconds>(
                        *until - std::chrono::steady_clock::now());
                }

                auto wait = -1;
                if (until || stop.stop_possible()) {
                    wait = static_cast<int>(
                        std::clamp(remaining, std::chrono::milliseconds::zero(), longest).count());
                }

                const auto result = ::poll(&target, 1, wait);
                if (result > 0) {
                    return {};
                }
                if (result == 0 && remaining <= longest) {
                    return std::unexpected(rei::error{net::make_error_code(net::error_code::timed_out),
                                                      "socket operation timed out"});
                }
                if (result == -1 && errno != EINTR) {
                    return std::unexpected(rei::error{detail::errno_code(), "failed to wait for socket"});
                }
            }
        }

        auto wait_ready(backend::native_handle descriptor, short events,
                        std::optional<std::chrono::steady_clock::time_point> deadline,
                        const std::stop_token& stop) -> std::expected<void, rei::error> {
            if (!deadline) {
                return {};
            }

            return detail::wait_until(descriptor, events, deadline, stop);
        }

        // getaddrinfo and getnameinfo report EAI_SYSTEM failures through errno.
        auto address_error_code(std::int32_t result) -> std::error_code {
            if (result == EAI_NONAME) {
                return net::make_error_code(net::error_code::host_not_found);
            }

            static const detail::address_error_category category;
            return result == EAI_SYSTEM ? detail::errno_code() : std::error_code(result, category);
        }

        auto native_domain(net::communication_domain domain) -> std::int32_t {
            return domain == net::communication_domain::ipv4 ? AF_INET : AF_INET6;
        }

        auto native_type(net::transport_protocol protocol) -> std::int32_t {
            return protocol == net::transport_protocol::tcp ? SOCK_STREAM : SOCK_DGRAM;
        }

        auto native_protocol(net::transport_protocol protocol) -> std::int32_t {
            return protocol == net::transport_protocol::tcp ? IPPROTO_TCP : IPPROTO_UDP;
        }

        auto resolve_address(const net::ip_endpoint& endpoint, net::communication_domain domain,
                             net::transport_protocol protocol, std::int32_t flags = 0)
            -> std::expected<detail::socket_address, rei::error> {
            if (((flags & AI_PASSIVE) == 0 && endpoint.address.empty()) || endpoint.address.contains('\0')) {
                return std::unexpected(
                    rei::error{std::make_error_code(std::errc::invalid_argument), "invalid socket address"});
            }

            addrinfo hints{};
            hints.ai_family = detail::native_domain(domain);
            hints.ai_socktype = detail::native_type(protocol);
            hints.ai_protocol = detail::native_protocol(protocol);
            hints.ai_flags = AI_NUMERICSERV | flags;

            const auto service = std::to_string(endpoint.port);
            addrinfo* addresses = nullptr;
            const auto result = ::getaddrinfo(endpoint.address.empty() ? nullptr : endpoint.address.c_str(),
                                              service.c_str(), &hints, &addresses);
            if (result != 0) {
                return std::unexpected(
                    rei::error{detail::address_error_code(result),
                               std::format("failed to resolve [{}]:{}", endpoint.address, endpoint.port)});
            }

            const std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> owner(addresses, ::freeaddrinfo);
            if (addresses == nullptr || addresses->ai_addrlen > sizeof(sockaddr_storage)) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::address_not_available),
                                                  "no usable socket address"});
            }

            detail::socket_address address{};
            address.size = addresses->ai_addrlen;
            std::memcpy(&address.storage, addresses->ai_addr, address.size);

            return address;
        }

        auto resolve_until(const net::ip_endpoint& endpoint, net::communication_domain domain,
                           net::transport_protocol protocol,
                           std::optional<std::chrono::steady_clock::time_point> until,
                           const std::stop_token& stop) -> std::expected<detail::socket_address, rei::error> {
            if (!until && !stop.stop_possible()) {
                return detail::resolve_address(endpoint, domain, protocol);
            }

            auto numeric = detail::resolve_address(endpoint, domain, protocol, AI_NUMERICHOST);
            if (numeric) {
                return numeric;
            }

            return detail::look_up_until(
                endpoint,
                [domain, protocol](
                    const net::ip_endpoint& name) -> std::expected<detail::socket_address, rei::error> {
                    return detail::resolve_address(name, domain, protocol);
                },
                until, stop);
        }

        auto to_endpoint(const detail::socket_address& address)
            -> std::expected<net::ip_endpoint, rei::error> {
            std::array<char, NI_MAXHOST> host;
            const auto result =
                ::getnameinfo(reinterpret_cast<const sockaddr*>(&address.storage), address.size, host.data(),
                              host.size(), nullptr, 0, NI_NUMERICHOST);
            if (result != 0) {
                return std::unexpected(
                    rei::error{detail::address_error_code(result), "failed to format socket address"});
            }

            std::uint16_t port;
            if (address.storage.ss_family == AF_INET) {
#if defined(__APPLE__)
                port = ntohs(reinterpret_cast<const sockaddr_in*>(&address.storage)->sin_port);
#else
                port = ::ntohs(reinterpret_cast<const sockaddr_in*>(&address.storage)->sin_port);
#endif
            } else if (address.storage.ss_family == AF_INET6) {
#if defined(__APPLE__)
                port = ntohs(reinterpret_cast<const sockaddr_in6*>(&address.storage)->sin6_port);
#else
                port = ::ntohs(reinterpret_cast<const sockaddr_in6*>(&address.storage)->sin6_port);
#endif
            } else {
                return std::unexpected(
                    rei::error{std::make_error_code(std::errc::address_family_not_supported),
                               "unsupported socket address family"});
            }

            return net::ip_endpoint{
                .address = host.data(),
                .port = port,
            };
        }

        auto receive_message(backend::native_handle descriptor, std::span<std::byte> buffer,
                             std::optional<std::chrono::steady_clock::time_point> deadline,
                             const std::stop_token& stop, detail::socket_address* sender = nullptr)
            -> std::expected<std::size_t, rei::error> {
            iovec data{
                .iov_base = buffer.data(),
                .iov_len = buffer.size(),
            };

            msghdr message{};
            message.msg_iov = &data;
            message.msg_iovlen = 1;
            if (sender != nullptr) {
                message.msg_name = &sender->storage;
                message.msg_namelen = sizeof(sender->storage);
            }

            ssize_t result{};
            do {
                auto ready = detail::wait_ready(descriptor, POLLIN, deadline, stop);
                if (!ready) {
                    return std::unexpected(ready.error());
                }

                result = ::recvmsg(descriptor, &message, deadline ? MSG_DONTWAIT : 0);
            } while (result == -1 && detail::should_retry(deadline.has_value()));
            if (result == -1) {
                return std::unexpected(
                    rei::error{detail::transfer_error_code(), "failed to receive socket data"});
            }
            if ((message.msg_flags & MSG_TRUNC) != 0) {
                return std::unexpected(rei::error{std::make_error_code(std::errc::message_size),
                                                  "receive buffer is too small for datagram"});
            }

            if (sender != nullptr) {
                sender->size = message.msg_namelen;
            }

            return static_cast<std::size_t>(result);
        }

        // A null receiver sends on the connected peer.
        auto send_message(backend::native_handle descriptor, std::span<const std::byte> data,
                          const detail::socket_address* receiver,
                          std::optional<std::chrono::steady_clock::time_point> deadline,
                          const std::stop_token& stop) -> std::expected<std::size_t, rei::error> {
            const auto* name =
                receiver != nullptr ? reinterpret_cast<const sockaddr*>(&receiver->storage) : nullptr;
            const socklen_t size = receiver != nullptr ? receiver->size : 0;

            // There is nearly always room in the send buffer, so waiting comes after a send that found none.
            ssize_t result{};
            while (true) {
                result = ::sendto(descriptor, data.data(), data.size(),
                                  detail::send_flags | (deadline ? MSG_DONTWAIT : 0), name, size);
                if (result != -1 || !detail::should_retry(deadline.has_value())) {
                    break;
                }

                auto ready = detail::wait_ready(descriptor, POLLOUT, deadline, stop);
                if (!ready) {
                    return std::unexpected(ready.error());
                }
            }
            if (result == -1) {
                return std::unexpected(
                    rei::error{detail::transfer_error_code(), "failed to send socket data"});
            }

            return static_cast<std::size_t>(result);
        }

        // Expects a non-blocking descriptor.
        auto connect_until(backend::native_handle descriptor, const net::ip_endpoint& endpoint,
                           const detail::socket_address& address,
                           std::chrono::steady_clock::time_point deadline, const std::stop_token& stop)
            -> std::expected<void, rei::error> {
            if (::connect(descriptor, reinterpret_cast<const sockaddr*>(&address.storage), address.size) ==
                0) {
                return {};
            }
            if (errno != EINPROGRESS && errno != EINTR) {
                return std::unexpected(
                    rei::error{detail::errno_code(), std::format("failed to connect socket to [{}]:{}",
                                                                 endpoint.address, endpoint.port)});
            }

            auto ready = detail::wait_ready(descriptor, POLLOUT, deadline, stop);
            if (!ready) {
                return std::unexpected(
                    rei::error{ready.error().code(), std::format("failed to connect socket to [{}]:{}",
                                                                 endpoint.address, endpoint.port)});
            }

            int error{};
            socklen_t size = sizeof(error);
            if (::getsockopt(descriptor, SOL_SOCKET, SO_ERROR, &error, &size) == -1) {
                return std::unexpected(rei::error{detail::errno_code(), "failed to get connection status"});
            }
            if (error != 0) {
                return std::unexpected(rei::error{
                    std::error_code(error, std::generic_category()),
                    std::format("failed to connect socket to [{}]:{}", endpoint.address, endpoint.port)});
            }

            return {};
        }
    } // namespace
} // namespace rei::net::backend::detail

namespace rei::net::backend {
    auto resolve(const net::ip_endpoint& endpoint, net::communication_domain domain,
                 net::transport_protocol protocol, std::optional<std::chrono::steady_clock::time_point> until,
                 const std::stop_token& stop) -> std::expected<net::ip_endpoint, rei::error> {
        auto address = detail::resolve_until(endpoint, domain, protocol, until, stop);
        if (!address) {
            return std::unexpected(address.error());
        }

        return detail::to_endpoint(*address);
    }

    socket_backend::socket_backend(net::communication_domain domain,
                                   net::transport_protocol protocol) noexcept
        : m_domain(domain), m_protocol(protocol) {}

    socket_backend::socket_backend(socket_backend&& other) noexcept
        : m_socket(std::exchange(other.m_socket, -1)), m_domain(other.m_domain), m_protocol(other.m_protocol),
          m_timeout(other.m_timeout), m_deadline(other.m_deadline), m_stop(std::move(other.m_stop)),
          m_non_blocking(other.m_non_blocking) {}

    auto socket_backend::operator=(socket_backend&& other) noexcept -> socket_backend& {
        if (this != &other) {
            if (is_open()) {
                ::close(m_socket);
            }

            m_socket = std::exchange(other.m_socket, -1);
            m_domain = other.m_domain;
            m_protocol = other.m_protocol;
            m_timeout = other.m_timeout;
            m_deadline = other.m_deadline;
            m_stop = std::move(other.m_stop);
            m_non_blocking = other.m_non_blocking;
        }

        return *this;
    }

    socket_backend::~socket_backend() {
        if (is_open()) {
            ::close(m_socket);
        }
    }

    auto socket_backend::_configure() -> std::expected<void, rei::error> {
        const auto flags = ::fcntl(m_socket, F_GETFD);
        if (flags == -1 || ::fcntl(m_socket, F_SETFD, flags | FD_CLOEXEC) == -1) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to mark socket close-on-exec"});
        }

#ifdef SO_NOSIGPIPE
        // TODO: OpenBSD something
#endif

        if (m_protocol == net::transport_protocol::tcp) {
            (void)set_no_delay(true);
        }

        return this->set_non_blocking(false);
    }

    auto socket_backend::_wait_end() const
        -> std::expected<std::optional<std::chrono::steady_clock::time_point>, rei::error> {
        if (m_non_blocking) {
            return std::nullopt;
        }

        const auto end = wait_end();
        if (!end || (!detail::always_non_blocking && !m_stop.stop_possible())) {
            return end;
        }

        return end->value_or(std::chrono::steady_clock::time_point::max());
    }

    auto socket_backend::wait_end() const
        -> std::expected<std::optional<std::chrono::steady_clock::time_point>, rei::error> {
        if (m_stop.stop_requested()) {
            return std::unexpected(
                rei::error{std::make_error_code(std::errc::operation_canceled), "a stop was requested"});
        }

        const auto now = std::chrono::steady_clock::now();
        if (m_deadline && *m_deadline <= now) {
            return std::unexpected(
                rei::error{net::make_error_code(net::error_code::timed_out), "socket deadline passed"});
        }
        if (!m_timeout) {
            return m_deadline;
        }

        const auto latest = m_deadline.value_or(std::chrono::steady_clock::time_point::max());
        const auto ends_first = *m_timeout < std::chrono::floor<std::chrono::milliseconds>(latest - now);

        return ends_first ? now + *m_timeout : latest;
    }

    auto socket_backend::make(net::communication_domain domain, net::transport_protocol protocol)
        -> std::expected<backend::socket_backend, rei::error> {
        if (domain != net::communication_domain::ipv4 && domain != net::communication_domain::ipv6) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::address_family_not_supported),
                                              "unsupported socket domain"});
        }
        if (protocol != net::transport_protocol::tcp && protocol != net::transport_protocol::udp) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::protocol_not_supported),
                                              "only TCP and UDP sockets are supported"});
        }

        backend::socket_backend out{domain, protocol};
        out.m_socket = ::socket(detail::native_domain(domain), detail::native_type(protocol),
                                detail::native_protocol(protocol));
        if (!out.is_open()) {
            return std::unexpected(
                rei::error{detail::errno_code(),
                           std::format("failed to create POSIX socket ({}, {})",
                                       magic_enum::enum_name(domain), magic_enum::enum_name(protocol))});
        }

        auto configured = out._configure();
        if (!configured) {
            return std::unexpected(configured.error());
        }

        return out;
    }

    auto socket_backend::readable() const noexcept -> bool {
        pollfd target{.fd = m_socket, .events = POLLIN, .revents = 0};

        int result{};
        do {
            result = ::poll(&target, 1, 0);
        } while (result == -1 && errno == EINTR);

        // A closed socket and a failed poll count too: a receive wouldn't wait there either.
        return !is_open() || result != 0;
    }

    auto socket_backend::wait_readable(std::optional<std::chrono::steady_clock::time_point> until) const
        -> std::expected<void, rei::error> {
        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot wait on a closed socket"});
        }

        return detail::wait_until(m_socket, POLLIN, until, m_stop);
    }

    auto socket_backend::wait_writable(std::optional<std::chrono::steady_clock::time_point> until) const
        -> std::expected<void, rei::error> {
        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot wait on a closed socket"});
        }

        return detail::wait_until(m_socket, POLLOUT, until, m_stop);
    }

    auto socket_backend::close() -> std::expected<void, rei::error> {
        const auto descriptor = std::exchange(m_socket, -1);

        if (descriptor != -1 && ::close(descriptor) == -1) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to close socket"});
        }

        return {};
    }

    auto socket_backend::connect(const net::ip_endpoint& endpoint) -> std::expected<void, rei::error> {
        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot connect a closed socket"});
        }

        const auto wait_end = _wait_end();
        if (!wait_end) {
            return std::unexpected(
                rei::error{wait_end.error().code(), std::format("failed to connect socket to [{}]:{}",
                                                                endpoint.address, endpoint.port)});
        }

        auto address = detail::resolve_until(endpoint, m_domain, m_protocol, *wait_end, m_stop);
        if (!address) {
            return std::unexpected(address.error());
        }

        if (!*wait_end) {
            if (::connect(m_socket, reinterpret_cast<const sockaddr*>(&address->storage), address->size) ==
                -1) {
                return std::unexpected(
                    rei::error{detail::errno_code(), std::format("failed to connect socket to [{}]:{}",
                                                                 endpoint.address, endpoint.port)});
            }

            return {};
        }

        auto non_blocking = set_non_blocking(true);
        if (!non_blocking) {
            return non_blocking;
        }

        auto connected = detail::connect_until(m_socket, endpoint, *address, **wait_end, m_stop);
        auto restored = set_non_blocking(false);
        if (!connected) {
            return connected;
        }

        return restored;
    }

    auto socket_backend::bind(const net::ip_endpoint& local) -> std::expected<void, rei::error> {
        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot bind a closed socket"});
        }

        auto address = detail::resolve_address(local, m_domain, m_protocol, AI_PASSIVE);
        if (!address) {
            return std::unexpected(address.error());
        }

        if (::bind(m_socket, reinterpret_cast<const sockaddr*>(&address->storage), address->size) == -1) {
            return std::unexpected(
                rei::error{detail::errno_code(),
                           std::format("failed to bind socket to [{}]:{}", local.address, local.port)});
        }

        return {};
    }

    auto socket_backend::listen(std::int32_t backlog) -> std::expected<void, rei::error> {
        if (m_protocol != net::transport_protocol::tcp) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::operation_not_supported),
                                              "listen requires a TCP socket"});
        }

        if (backlog < 0) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                              "listen backlog cannot be negative"});
        }

        if (::listen(m_socket, backlog) == -1) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to listen on socket"});
        }

        return {};
    }

    auto socket_backend::accept() -> std::expected<backend::socket_backend, rei::error> {
        if (m_protocol != net::transport_protocol::tcp) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::operation_not_supported),
                                              "accept requires a TCP socket"});
        }

        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot accept on a closed socket"});
        }

        const auto wait_end = _wait_end();
        if (!wait_end) {
            return std::unexpected(wait_end.error());
        }

        backend::socket_backend out{m_domain, m_protocol};
        do {
            auto ready = detail::wait_ready(m_socket, POLLIN, *wait_end, m_stop);
            if (!ready) {
                return std::unexpected(ready.error());
            }

            out.m_socket = ::accept(m_socket, nullptr, nullptr);
        } while (!out.is_open() && detail::should_retry(wait_end->has_value()));

        if (!out.is_open()) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to accept socket"});
        }

        auto configured = out._configure();
        if (!configured) {
            return std::unexpected(configured.error());
        }

        return out;
    }

    auto socket_backend::send(std::span<const std::byte> data) -> std::expected<std::size_t, rei::error> {
        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot send on a closed socket"});
        }

        const auto wait_end = _wait_end();
        if (!wait_end) {
            return std::unexpected(wait_end.error());
        }

        return detail::send_message(m_socket, data, nullptr, *wait_end, m_stop);
    }

    auto socket_backend::send(std::span<const std::byte> data, std::chrono::steady_clock::time_point until)
        -> std::expected<std::size_t, rei::error> {
        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot send on a closed socket"});
        }

        return detail::send_message(m_socket, data, nullptr, until, m_stop);
    }

    auto socket_backend::receive(std::span<std::byte> buffer) -> std::expected<std::size_t, rei::error> {
        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot receive on a closed socket"});
        }

        if (m_protocol == net::transport_protocol::tcp && buffer.empty()) {
            return 0;
        }

        const auto wait_end = _wait_end();
        if (!wait_end) {
            return std::unexpected(wait_end.error());
        }

        auto received = detail::receive_message(m_socket, buffer, *wait_end, m_stop);
        if (received && *received == 0 && m_protocol == net::transport_protocol::tcp) {
            return std::unexpected(rei::error{net::make_error_code(net::error_code::connection_closed),
                                              "peer closed the connection"});
        }

        return received;
    }

    auto socket_backend::send_to(std::span<const std::byte> data, const net::ip_endpoint& remote)
        -> std::expected<std::size_t, rei::error> {
        if (m_protocol != net::transport_protocol::udp) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::operation_not_supported),
                                              "send_to requires a UDP socket"});
        }

        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot send on a closed socket"});
        }

        const auto wait_end = _wait_end();
        if (!wait_end) {
            return std::unexpected(wait_end.error());
        }

        auto address = detail::resolve_until(remote, m_domain, m_protocol, *wait_end, m_stop);
        if (!address) {
            return std::unexpected(address.error());
        }

        return detail::send_message(m_socket, data, &*address, *wait_end, m_stop);
    }

    auto socket_backend::receive_from(std::span<std::byte> buffer)
        -> std::expected<net::datagram_result, rei::error> {
        if (m_protocol != net::transport_protocol::udp) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::operation_not_supported),
                                              "receive_from requires a UDP socket"});
        }

        if (!is_open()) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::bad_file_descriptor),
                                              "cannot receive on a closed socket"});
        }

        const auto wait_end = _wait_end();
        if (!wait_end) {
            return std::unexpected(wait_end.error());
        }

        detail::socket_address address{};
        auto received = detail::receive_message(m_socket, buffer, *wait_end, m_stop, &address);
        if (!received) {
            return std::unexpected(received.error());
        }

        auto sender = detail::to_endpoint(address);
        if (!sender) {
            return std::unexpected(sender.error());
        }

        return net::datagram_result{.size = *received, .origin = std::move(*sender)};
    }

    auto socket_backend::shutdown(net::shutdown_mode mode) -> std::expected<void, rei::error> {
        int how{};
        switch (mode) {
        case net::shutdown_mode::receive:
            how = SHUT_RD;
            break;
        case net::shutdown_mode::send:
            how = SHUT_WR;
            break;
        case net::shutdown_mode::both:
            how = SHUT_RDWR;
            break;
        default:
            return std::unexpected(
                rei::error{std::make_error_code(std::errc::invalid_argument), "invalid shutdown mode"});
        }

        auto result = ::shutdown(m_socket, how);
        if (result == -1 && how == SHUT_RDWR && errno == ENOTCONN) {
            result = ::shutdown(m_socket, SHUT_WR);
        }
        if (result == -1) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to shut down socket"});
        }

        return {};
    }

    auto socket_backend::local_endpoint() const -> std::expected<net::ip_endpoint, rei::error> {
        detail::socket_address address{};
        address.size = sizeof(address.storage);

        if (::getsockname(m_socket, reinterpret_cast<sockaddr*>(&address.storage), &address.size) == -1) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to get local socket address"});
        }

        return detail::to_endpoint(address);
    }

    auto socket_backend::peer_endpoint() const -> std::expected<net::ip_endpoint, rei::error> {
        detail::socket_address address{};
        address.size = sizeof(address.storage);

        if (::getpeername(m_socket, reinterpret_cast<sockaddr*>(&address.storage), &address.size) == -1) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to get peer socket address"});
        }

        return detail::to_endpoint(address);
    }

    auto socket_backend::set_non_blocking(bool enabled) -> std::expected<void, rei::error> {
        const auto flags = ::fcntl(m_socket, F_GETFL);
        const auto non_blocking = enabled || detail::always_non_blocking;
        if (flags == -1 ||
            ::fcntl(m_socket, F_SETFL, non_blocking ? flags | O_NONBLOCK : flags & ~O_NONBLOCK) == -1) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to set socket blocking mode"});
        }

        m_non_blocking = enabled;

        return {};
    }

    auto socket_backend::set_reuse_address(bool enabled) -> std::expected<void, rei::error> {
        const int value = enabled ? 1 : 0;
        if (::setsockopt(m_socket, SOL_SOCKET, SO_REUSEADDR, &value, sizeof(value)) == -1) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to set socket address reuse"});
        }

        return {};
    }

    auto socket_backend::set_no_delay(bool enabled) -> std::expected<void, rei::error> {
        const int value = enabled ? 1 : 0;
        if (::setsockopt(m_socket, IPPROTO_TCP, TCP_NODELAY, &value, sizeof(value)) == -1) {
            return std::unexpected(rei::error{detail::errno_code(), "failed to set socket no-delay mode"});
        }

        return {};
    }

    auto socket_backend::set_timeout(std::optional<std::chrono::milliseconds> timeout)
        -> std::expected<void, rei::error> {
        if (timeout && timeout->count() < 0) {
            return std::unexpected(rei::error{std::make_error_code(std::errc::invalid_argument),
                                              "socket timeout cannot be negative"});
        }

        m_timeout = timeout;

        return {};
    }
} // namespace rei::net::backend
