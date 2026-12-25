#pragma once

#include <cstdint>

namespace rei::gpu::vk {
    struct ticket {
        std::uint32_t queue{};
        std::uint64_t value{};
    };
} // namespace rei::gpu::vk
