#pragma once

#include <functional>
#include <optional>

#include "rei/core/error.hpp"
#include "rei/gpu/metal/device.hpp"

namespace rei::gpu::metal::detail {
    struct outside_work {
        void* event;
        metal::ticket waits_for;
        metal::ticket signals;
        std::function<auto(std::optional<rei::error> failure)->void> ended;
    };
} // namespace rei::gpu::metal::detail
