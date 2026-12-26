#pragma once

#include <cstdint>
#include <expected>

#include "rei/core/error.hpp"
#include "rei/ml/array.hpp"

namespace rei::ml::backend {
    [[nodiscard]] auto check_sides(const ml::array& pictures) -> std::expected<void, rei::error>;
    [[nodiscard]] auto check_rows(const ml::array& table) -> std::expected<void, rei::error>;
    [[nodiscard]] auto check_count(const ml::array& counted) -> std::expected<void, rei::error>;
} // namespace rei::ml::backend
