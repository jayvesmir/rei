#include "rei/log/detail/output.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <mutex>
#include <span>
#include <string_view>
#include <system_error>

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

namespace rei::log::detail {
    namespace {
        // write(2) on macOS fails with EINVAL above INT_MAX bytes.
        constexpr auto longest_write = 1uz << 30;

        auto write_all(std::int32_t descriptor, std::span<const std::byte>& rest) -> std::error_code {
            while (!rest.empty()) {
                const auto written = ::write(descriptor, rest.data(), std::min(rest.size(), longest_write));
                if (written > 0) {
                    rest = rest.subspan(static_cast<std::size_t>(written));
                    continue;
                }
                if (written == 0) {
                    return {EIO, std::generic_category()};
                }

#if !defined(__wasm__)
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    auto room = pollfd{.fd = descriptor, .events = POLLOUT, .revents = 0};
                    if (::poll(&room, 1, -1) == 1) {
                        continue;
                    }
                }
#endif
                if (errno != EINTR) {
                    return {errno, std::generic_category()};
                }
            }

            return {};
        }
    } // namespace

    auto standard_stream::error() -> detail::standard_stream& {
        static auto& stream = *new detail::standard_stream{STDERR_FILENO};
        return stream;
    }

    auto standard_stream::output() -> detail::standard_stream& {
        static auto& stream = *new detail::standard_stream{STDOUT_FILENO};
        return stream;
    }

    auto standard_stream::shows_color() const -> bool {
#if defined(__wasm__)
        return false;
#else
        return ::isatty(static_cast<std::int32_t>(m_number)) == 1;
#endif
    }

    auto standard_stream::write(std::string_view text) -> std::error_code {
        if (m_number == STDOUT_FILENO) {
#if defined(__wasm__)
            std::fflush(nullptr);
#else
            std::fflush(stdout);
#endif
        }

        auto rest = std::as_bytes(std::span{text});
        const auto lock = std::scoped_lock{m_mutex};
        return write_all(static_cast<std::int32_t>(m_number), rest);
    }

#if !defined(__wasm__)
    system_file::~system_file() {
        if (m_handle) {
            ::close(static_cast<std::int32_t>(*m_handle));
        }
    }

    auto system_file::appending(const std::filesystem::path& path)
        -> std::expected<detail::system_file, std::error_code> {
        const auto descriptor = ::open(path.c_str(), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
        if (descriptor == -1) {
            return std::unexpected(std::error_code{errno, std::generic_category()});
        }

        return detail::system_file{descriptor};
    }

    auto system_file::replacing(const std::filesystem::path& path)
        -> std::expected<detail::system_file, std::error_code> {
        const auto descriptor = ::open(path.c_str(), O_WRONLY | O_TRUNC | O_CREAT | O_CLOEXEC, 0644);
        if (descriptor == -1) {
            return std::unexpected(std::error_code{errno, std::generic_category()});
        }

        return detail::system_file{descriptor};
    }

    auto system_file::reading(const std::filesystem::path& path)
        -> std::expected<detail::system_file, std::error_code> {
        const auto descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor == -1) {
            return std::unexpected(std::error_code{errno, std::generic_category()});
        }

        return detail::system_file{descriptor};
    }

    auto system_file::read(std::span<std::byte> bytes) const -> std::expected<std::size_t, std::error_code> {
        while (true) {
            const auto size = ::read(static_cast<std::int32_t>(*m_handle), bytes.data(), bytes.size());
            if (size >= 0) {
                return static_cast<std::size_t>(size);
            }
            if (errno != EINTR) {
                return std::unexpected(std::error_code{errno, std::generic_category()});
            }
        }
    }

    auto system_file::write(std::span<const std::byte>& rest) const -> std::error_code {
        return write_all(static_cast<std::int32_t>(*m_handle), rest);
    }

    auto rename_open_file(const std::filesystem::path& from, const std::filesystem::path& into)
        -> std::error_code {
        if (std::rename(from.c_str(), into.c_str()) == -1) {
            return {errno, std::generic_category()};
        }

        return {};
    }
#endif
} // namespace rei::log::detail
