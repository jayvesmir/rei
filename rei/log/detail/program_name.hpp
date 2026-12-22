#pragma once

#include <optional>
#include <string>

namespace rei::log::detail {
    [[nodiscard]] auto program_name() -> std::optional<std::string>;
} // namespace rei::log::detail
