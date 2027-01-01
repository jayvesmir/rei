#pragma once

#include <expected>

#include "rei/core/error.hpp"
#include "rei/formats/json.hpp"
#include "rei/formats/toml.hpp"

namespace rei::formats {
    [[nodiscard]] auto to_json(const toml::value& value) -> std::expected<json::value, rei::error>;
} // namespace rei::formats
