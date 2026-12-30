#include "rei/log/system/datagram.hpp"

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <expected>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"

namespace rei::log::detail {
    owned_descriptor::~owned_descriptor() {
        if (m_number) {
            ::close(*m_number);
        }
    }

    auto datagram_socket::open(const std::filesystem::path& path)
        -> std::expected<detail::datagram_socket, rei::error> {
        auto address = sockaddr_un{};
        address.sun_family = AF_UNIX;
        if (path.native().size() >= sizeof(address.sun_path)) {
            return std::unexpected(rei::error{
                std::make_error_code(std::errc::filename_too_long),
                "failed to open " + core::detail::path_text(path),
            });
        }
        path.native().copy(address.sun_path, sizeof(address.sun_path) - 1);

        auto descriptor = detail::owned_descriptor{::socket(AF_UNIX, SOCK_DGRAM, 0)};
        const auto* const native = reinterpret_cast<const sockaddr*>(&address);
        if (!descriptor.number() || ::fcntl(*descriptor.number(), F_SETFD, FD_CLOEXEC) == -1 ||
            ::connect(*descriptor.number(), native, sizeof(address)) == -1) {
            return std::unexpected(rei::error{
                {errno, std::generic_category()},
                "failed to open " + core::detail::path_text(path),
            });
        }

        auto nobody = sockaddr{};
        nobody.sa_family = AF_UNSPEC;
        ::connect(*descriptor.number(), &nobody, sizeof(nobody));
        return detail::datagram_socket{std::move(descriptor), address};
    }

    auto datagram_socket::_send(msghdr message) const -> std::expected<void, rei::error> {
        auto address = m_address;
        message.msg_name = &address;
        message.msg_namelen = sizeof(address);

        while (::sendmsg(*m_descriptor.number(), &message, MSG_NOSIGNAL) == -1) {
            if (errno != EINTR) {
                return std::unexpected(rei::error{
                    {errno, std::generic_category()},
                    std::string{"failed to send to "} + m_address.sun_path,
                });
            }
        }

        return {};
    }

    auto datagram_socket::send(std::string_view bytes) const -> std::expected<void, rei::error> {
        auto data = iovec{
            .iov_base = const_cast<char*>(bytes.data()),
            .iov_len = bytes.size(),
        };
        auto message = msghdr{};
        message.msg_iov = &data;
        message.msg_iovlen = 1;
        return _send(message);
    }

#if defined(__linux__)
    auto datagram_socket::send_in_sealed_file(std::string_view bytes) const
        -> std::expected<void, rei::error> {
        const auto file =
            detail::owned_descriptor{::memfd_create("rei::log", MFD_CLOEXEC | MFD_ALLOW_SEALING)};
        auto complete = file.number().has_value();
        while (complete && !bytes.empty()) {
            const auto size = ::write(*file.number(), bytes.data(), bytes.size());
            complete = size > 0 || errno == EINTR;
            bytes.remove_prefix(size > 0 ? static_cast<std::size_t>(size) : 0);
        }

        constexpr auto seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL;
        if (!complete || ::fcntl(*file.number(), F_ADD_SEALS, seals) == -1) {
            return std::unexpected(rei::error{
                {errno, std::generic_category()},
                std::string{"failed to make a file for "} + m_address.sun_path,
            });
        }

        const auto number = *file.number();
        alignas(cmsghdr) auto control = std::array<std::byte, CMSG_SPACE(sizeof(number))>{};
        auto message = msghdr{};
        message.msg_control = control.data();
        message.msg_controllen = control.size();

        auto* const header = CMSG_FIRSTHDR(&message);
        header->cmsg_level = SOL_SOCKET;
        header->cmsg_type = SCM_RIGHTS;
        header->cmsg_len = CMSG_LEN(sizeof(number));
        std::memcpy(CMSG_DATA(header), &number, sizeof(number));
        return _send(message);
    }
#endif
} // namespace rei::log::detail
