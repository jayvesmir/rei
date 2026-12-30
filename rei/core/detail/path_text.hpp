#pragma once

#include <filesystem>
#include <string>

namespace rei::core::detail {
    [[nodiscard]] inline auto path_text(const std::filesystem::path& path) -> std::string {
        const auto text = path.u8string();
        return {text.begin(), text.end()};
    }
} // namespace rei::core::detail
