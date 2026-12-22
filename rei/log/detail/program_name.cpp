#include "rei/log/detail/program_name.hpp"

#include <optional>
#include <string>

#if defined(_WIN32)
#include <windows.h>

#include <array>
#include <filesystem>
#include <string_view>
#elif defined(__APPLE__)
#include <cstdlib>
#elif defined(__linux__)
#include <cerrno>
#endif

namespace rei::log::detail {
    auto program_name() -> std::optional<std::string> {
        auto name = std::string{};
#if defined(_WIN32)
        auto file = std::array<wchar_t, 32'768>{};
        const auto size = GetModuleFileNameW(nullptr, file.data(), static_cast<DWORD>(file.size()));
        const auto stem = std::filesystem::path{std::wstring_view{file.data(), size}}.filename().u8string();
        name.assign(stem.begin(), stem.end());
#elif defined(__APPLE__)
        name = getprogname();
#elif defined(__linux__)
        name = program_invocation_short_name;
#endif

        return name.empty() ? std::nullopt : std::optional{name};
    }
} // namespace rei::log::detail
