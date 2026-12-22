#pragma once

#include <functional>
#include <optional>

#include <AudioToolbox/AUComponent.h>

namespace rei::media::apple {
    struct unit_hook {
        std::function<auto(AudioUnit unit)->void> opened;
        bool offline{};
    };

    auto hook_units(std::optional<apple::unit_hook> hook) -> void;
} // namespace rei::media::apple
