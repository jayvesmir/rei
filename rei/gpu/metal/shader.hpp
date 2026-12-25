#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "rei/gpu/metal/pipeline.hpp"

namespace rei::gpu::metal {
    struct group_axis {
        std::uint32_t threads;
        std::optional<std::uint32_t> constant{};
    };

    struct shader_text {
        std::string_view name;
        std::string_view text;
        std::string_view function;
        std::array<metal::group_axis, 3> group;
    };

    struct specialization {
        std::uint32_t id;
        std::uint32_t bits;
    };

    [[nodiscard]] auto specialized(const metal::shader_text& shader,
                                   std::span<const metal::specialization> constants)
        -> metal::compute_pipeline_options;
} // namespace rei::gpu::metal
