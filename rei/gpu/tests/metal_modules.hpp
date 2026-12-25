#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace rei::gpu::tests {
    [[nodiscard]] auto modules_of(std::string_view kernel) noexcept
        -> std::span<const std::span<const std::uint32_t>>;
} // namespace rei::gpu::tests
