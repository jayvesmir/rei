#pragma once

#include <optional>
#include <string>
#include <string_view>

#include "rei/core/error.hpp"

namespace rei::formats {
    [[nodiscard]] auto excerpt(std::string_view text, const rei::error& error) -> std::optional<std::string>;
} // namespace rei::formats
