#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <span>
#include <system_error>
#include <utility>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "rei/core/detail/path_text.hpp"
#include "rei/core/error.hpp"
#include "rei/core/mapped_file.hpp"

namespace rei::core {
    namespace {
        auto unmap(std::span<const std::byte> bytes) noexcept -> void {
            if (bytes.empty()) {
                return;
            }

#if defined(_WIN32)
            UnmapViewOfFile(bytes.data());
#else
            ::munmap(const_cast<std::byte*>(bytes.data()), bytes.size());
#endif
        }
    } // namespace

    mapped_file::mapped_file(std::span<const std::byte> bytes) noexcept : m_bytes(bytes) {}

    mapped_file::mapped_file(mapped_file&& other) noexcept : m_bytes(std::exchange(other.m_bytes, {})) {}

    auto mapped_file::operator=(mapped_file&& other) noexcept -> mapped_file& {
        if (this != &other) {
            unmap(m_bytes);
            m_bytes = std::exchange(other.m_bytes, {});
        }

        return *this;
    }

    mapped_file::~mapped_file() {
        unmap(m_bytes);
    }

    auto mapped_file::open(const std::filesystem::path& file)
        -> std::expected<core::mapped_file, rei::error> {
#if defined(_WIN32)
        auto* const handle =
            CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            auto code = std::error_code{static_cast<std::int32_t>(GetLastError()), std::system_category()};
            auto ignored = std::error_code{};
            if (std::filesystem::is_directory(file, ignored)) {
                code = std::make_error_code(std::errc::is_a_directory);
            }
            return std::unexpected(rei::error{code, "failed to map " + detail::path_text(file)});
        }

        auto size = LARGE_INTEGER{};
        if (GetFileSizeEx(handle, &size) == 0) {
            const auto code = GetLastError();
            CloseHandle(handle);
            return std::unexpected(rei::error{
                {static_cast<std::int32_t>(code), std::system_category()},
                "failed to map " + detail::path_text(file),
            });
        }
        if (size.QuadPart == 0) {
            CloseHandle(handle);
            return core::mapped_file{std::span<const std::byte>{}};
        }

        auto* const mapping = CreateFileMappingW(handle, nullptr, PAGE_READONLY,
                                                 static_cast<DWORD>(size.HighPart), size.LowPart, nullptr);
        if (mapping == nullptr) {
            const auto code = GetLastError();
            CloseHandle(handle);
            return std::unexpected(rei::error{
                {static_cast<std::int32_t>(code), std::system_category()},
                "failed to map " + detail::path_text(file),
            });
        }

        const auto* const view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        const auto code = GetLastError();
        CloseHandle(mapping);
        CloseHandle(handle);
        if (view == nullptr) {
            return std::unexpected(rei::error{
                {static_cast<std::int32_t>(code), std::system_category()},
                "failed to map " + detail::path_text(file),
            });
        }

        return core::mapped_file{std::span{
            static_cast<const std::byte*>(view),
            static_cast<std::size_t>(size.QuadPart),
        }};
#else
        const auto descriptor = ::open(file.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (descriptor == -1) {
            return std::unexpected(rei::error{
                {errno, std::generic_category()},
                "failed to map " + detail::path_text(file),
            });
        }

        struct stat status{};
        if (::fstat(descriptor, &status) == -1) {
            const auto code = errno;
            ::close(descriptor);
            return std::unexpected(rei::error{
                {code, std::generic_category()},
                "failed to map " + detail::path_text(file),
            });
        }
        if (!S_ISREG(status.st_mode)) {
            ::close(descriptor);
            return std::unexpected(rei::error{
                {S_ISDIR(status.st_mode) ? EISDIR : ENODEV, std::generic_category()},
                "failed to map " + detail::path_text(file),
            });
        }
        if (status.st_size == 0) {
            auto first = std::byte{};
            const auto count = ::read(descriptor, &first, 1);
            if (count == 0) {
                ::close(descriptor);
                return core::mapped_file{std::span<const std::byte>{}};
            }
            if (count == -1 || ::fstat(descriptor, &status) == -1) {
                const auto code = errno;
                ::close(descriptor);
                return std::unexpected(rei::error{
                    {code, std::generic_category()},
                    "failed to map " + detail::path_text(file),
                });
            }
        }
        if (status.st_size == 0) {
            ::close(descriptor);
            return std::unexpected(rei::error{
                {ENODEV, std::generic_category()},
                "failed to map " + detail::path_text(file) + ", which has content but reports a size of 0",
            });
        }

        if (std::cmp_greater(status.st_size, std::numeric_limits<std::size_t>::max())) {
            ::close(descriptor);
            return std::unexpected(rei::error{
                {EFBIG, std::generic_category()},
                "failed to map " + detail::path_text(file),
            });
        }

        const auto size = static_cast<std::size_t>(status.st_size);
        auto* const address = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, descriptor, 0);
        const auto code = errno;
        ::close(descriptor);
        if (address == MAP_FAILED) {
            return std::unexpected(rei::error{
                {code, std::generic_category()},
                "failed to map " + detail::path_text(file),
            });
        }

        return core::mapped_file{std::span{static_cast<const std::byte*>(address), size}};
#endif
    }

    auto mapped_file::bytes() const noexcept -> std::span<const std::byte> {
        return m_bytes;
    }
} // namespace rei::core
