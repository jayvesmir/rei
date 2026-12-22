#include "rei/log/detail/output.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <expected>
#include <filesystem>
#include <mutex>
#include <span>
#include <string_view>
#include <system_error>

#include <windows.h>

#include "rei/log/backend/windows/utf16.hpp"

namespace rei::log::detail {
    namespace {
        constexpr auto shared = DWORD{FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE};
        constexpr auto longest_transfer = 1uz << 30;

        template <typename Write, typename Unit>
        auto write_all(Write write, HANDLE handle, std::span<const Unit>& rest) -> std::error_code {
            while (!rest.empty()) {
                const auto size = static_cast<DWORD>(std::min(rest.size(), longest_transfer));
                auto written = DWORD{};
                if (write(handle, rest.data(), size, &written, nullptr) == 0) {
                    return {static_cast<std::int32_t>(GetLastError()), std::system_category()};
                }
                if (written == 0) {
                    return std::make_error_code(std::errc::resource_unavailable_try_again);
                }
                rest = rest.subspan(written);
            }

            return {};
        }
    } // namespace

    auto standard_stream::error() -> detail::standard_stream& {
        static auto& stream = *new detail::standard_stream{STD_ERROR_HANDLE};
        return stream;
    }

    auto standard_stream::output() -> detail::standard_stream& {
        static auto& stream = *new detail::standard_stream{STD_OUTPUT_HANDLE};
        return stream;
    }

    auto standard_stream::shows_color() const -> bool {
        auto* const handle = GetStdHandle(m_number);
        auto mode = DWORD{};
        return GetConsoleMode(handle, &mode) != 0 &&
               SetConsoleMode(handle, mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING) !=
                   0;
    }

    auto standard_stream::write(std::string_view text) -> std::error_code {
        if (m_number == STD_OUTPUT_HANDLE) {
            std::fflush(stdout);
        }

        auto* const handle = GetStdHandle(m_number);
        auto mode = DWORD{};
        if (GetConsoleMode(handle, &mode) != 0) {
            const auto wide = detail::to_utf16(text);
            auto rest = std::span{std::wstring_view{wide}};
            const auto lock = std::scoped_lock{m_mutex};
            return write_all(WriteConsoleW, handle, rest);
        }

        auto rest = std::as_bytes(std::span{text});
        const auto lock = std::scoped_lock{m_mutex};
        return write_all(WriteFile, handle, rest);
    }

    system_file::~system_file() {
        if (m_handle) {
            CloseHandle(reinterpret_cast<HANDLE>(*m_handle));
        }
    }

    auto system_file::appending(const std::filesystem::path& path)
        -> std::expected<detail::system_file, std::error_code> {
        auto* const handle = CreateFileW(path.c_str(), FILE_APPEND_DATA | SYNCHRONIZE, shared, nullptr,
                                         OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            return std::unexpected(
                std::error_code{static_cast<std::int32_t>(GetLastError()), std::system_category()});
        }

        return detail::system_file{reinterpret_cast<std::intptr_t>(handle)};
    }

    auto system_file::replacing(const std::filesystem::path& path)
        -> std::expected<detail::system_file, std::error_code> {
        auto* const handle = CreateFileW(path.c_str(), GENERIC_WRITE, shared, nullptr, CREATE_ALWAYS,
                                         FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            return std::unexpected(
                std::error_code{static_cast<std::int32_t>(GetLastError()), std::system_category()});
        }

        return detail::system_file{reinterpret_cast<std::intptr_t>(handle)};
    }

    auto system_file::reading(const std::filesystem::path& path)
        -> std::expected<detail::system_file, std::error_code> {
        auto* const handle = CreateFileW(path.c_str(), GENERIC_READ, shared, nullptr, OPEN_EXISTING,
                                         FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            return std::unexpected(
                std::error_code{static_cast<std::int32_t>(GetLastError()), std::system_category()});
        }

        return detail::system_file{reinterpret_cast<std::intptr_t>(handle)};
    }

    auto system_file::read(std::span<std::byte> bytes) const -> std::expected<std::size_t, std::error_code> {
        const auto size = static_cast<DWORD>(std::min(bytes.size(), longest_transfer));
        auto got = DWORD{};
        if (ReadFile(reinterpret_cast<HANDLE>(*m_handle), bytes.data(), size, &got, nullptr) == 0) {
            return std::unexpected(
                std::error_code{static_cast<std::int32_t>(GetLastError()), std::system_category()});
        }

        return got;
    }

    auto system_file::write(std::span<const std::byte>& rest) const -> std::error_code {
        return write_all(WriteFile, reinterpret_cast<HANDLE>(*m_handle), rest);
    }

    auto rename_open_file(const std::filesystem::path& from, const std::filesystem::path& into)
        -> std::error_code {
        if (MoveFileExW(from.c_str(), into.c_str(), 0) == 0) {
            return {static_cast<std::int32_t>(GetLastError()), std::system_category()};
        }

        return {};
    }
} // namespace rei::log::detail
