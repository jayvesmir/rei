#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string_view>

#include "rei/core/error.hpp"

namespace rei::ml::backend::vk {
    [[nodiscard]] auto modules_of(std::string_view kernel) noexcept
        -> std::span<const std::span<const std::uint32_t>>;
    [[nodiscard]] auto module_of(std::string_view kernel, std::uint32_t variant)
        -> std::expected<std::span<const std::uint32_t>, rei::error>;
} // namespace rei::ml::backend::vk
