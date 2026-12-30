#pragma once

#include <cstdint>
#include <expected>
#include <format>
#include <functional>
#include <optional>
#include <source_location>
#include <string>
#include <string_view>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/shape.hpp"
#include "rei/ml/tensor.hpp"

namespace rei::ml {
    enum class path : std::uint8_t { hardware, generic, converted };
    enum class engine_kind : std::uint8_t { vk, metal, cpu };
    enum class preference : std::uint8_t { speed, accuracy };
    enum class matrix_units : std::uint8_t { where_faster, wherever_possible, never };

    using wait_handler = std::function<auto(std::expected<void, rei::error> ended)->void>;
    using read_handler = std::function<auto(std::expected<ml::tensor, rei::error> value)->void>;

    [[nodiscard]] auto to_string(ml::path path) noexcept -> std::string_view;
    [[nodiscard]] auto to_string(ml::engine_kind kind) noexcept -> std::string_view;

    struct engine_options {
        std::optional<ml::engine_kind> kind{};
        bool narrow_float64{false};
        bool fuse{true};
        ml::preference prefer{ml::preference::speed};
        std::optional<std::uint64_t> memory_limit{};
        bool overwrite_freed{false};
        std::string name{};
    };

    struct engine_step {
        std::string operation;
        ml::dtype dtype;
        ml::shape shape;
        std::optional<ml::path> path;
        std::optional<std::string_view> kernel{};
        std::source_location location;
        std::vector<std::string_view> fused{};
        bool held{false};
    };

    struct engine_memory {
        std::uint64_t used{};
        std::uint64_t spare{};
        std::uint64_t peak{};
    };
} // namespace rei::ml

template <> struct std::formatter<rei::ml::path> : std::formatter<std::string_view> {
    template <typename Context>
    auto format(rei::ml::path path, Context& context) const -> typename Context::iterator {
        return std::formatter<std::string_view>::format(rei::ml::to_string(path), context);
    }
};
