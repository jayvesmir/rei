#pragma once

#include <string>
#include <utility>

#include "magic_enum/magic_enum.hpp"

#include "rei/core/detail/formatters.hpp"

namespace rei::core::detail {
    template <typename Enum> auto enum_text(Enum value) -> std::string {
        const auto name = magic_enum::enum_name(value);
        return name.empty() ? std::to_string(std::to_underlying(value)) : std::string{name};
    }
} // namespace rei::core::detail
