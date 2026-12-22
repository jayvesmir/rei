#pragma once

#include <string>
#include <string_view>

namespace rei::log::detail {
    [[nodiscard]] auto to_utf16(std::string_view text) -> std::wstring;
} // namespace rei::log::detail
