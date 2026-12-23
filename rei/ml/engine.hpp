#pragma once

#include <cstdint>
#include <format>
#include <optional>
#include <source_location>
#include <string_view>

#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"

namespace rei::ml {
    enum class path : std::uint8_t { hardware, generic, converted };

    [[nodiscard]] auto to_string(ml::path path) noexcept -> std::string_view;

    struct engine_step {
        std::string_view operation;
        ml::dtype dtype;
        ml::shape shape;
        std::optional<ml::path> path;
        std::source_location location;
    };

    struct engine_memory {
        std::uint64_t used{};
        std::uint64_t spare{};
        std::uint64_t peak{};
    };
} // namespace rei::ml

template <> struct std::formatter<rei::ml::path> : std::formatter<std::string_view> {
    auto format(rei::ml::path path, std::format_context& context) const -> std::format_context::iterator {
        return std::formatter<std::string_view>::format(rei::ml::to_string(path), context);
    }
};
