#pragma once

#include "rei/core/error.hpp"
#include "rei/log/record.hpp"

namespace rei::log::detail {
    auto report(const rei::error& error) noexcept -> void;
    auto report(const log::record& record) noexcept -> void;
} // namespace rei::log::detail
