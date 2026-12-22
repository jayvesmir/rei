#include "rei/log/backend/windows/utf16.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <windows.h>

namespace rei::log::detail {
    auto to_utf16(std::string_view text) -> std::wstring {
        const auto bytes = static_cast<std::int32_t>(text.size());
        auto wide = std::wstring(text.size(), L'\0');
        const auto units = MultiByteToWideChar(CP_UTF8, 0, text.data(), bytes, wide.data(), bytes);
        wide.resize(static_cast<std::size_t>(units));
        return wide;
    }
} // namespace rei::log::detail
