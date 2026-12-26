#pragma once

#include <cstdint>

namespace rei::ml {
    enum class path : std::uint8_t { hardware, generic, converted };

    struct engine_memory {
        std::uint64_t used{};
        std::uint64_t spare{};
        std::uint64_t peak{};
    };
} // namespace rei::ml
