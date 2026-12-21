#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "rei/gpu/vk/device.hpp"
#include "rei/gpu/vk/vocabulary.hpp"
#include "rei/ml/dtype.hpp"
#include "rei/ml/model.hpp"

namespace rei::ml::vk {
    enum class level : std::uint8_t { bits, storage, arithmetic };

    struct levels {
        bool bits{};
        bool storage{};
        bool arithmetic{};
    };

    [[nodiscard]] auto support(const gpu::vk::device& device, ml::dtype dtype) noexcept -> vk::levels;

    [[nodiscard]] auto features(ml::dtype dtype, vk::level level) noexcept
        -> std::optional<std::span<const gpu::vk::feature>>;
    [[nodiscard]] auto features(const ml::model& model, vk::level level) -> std::vector<gpu::vk::feature>;

    [[nodiscard]] auto component(ml::dtype dtype) noexcept -> std::optional<gpu::vk::component_type>;
    [[nodiscard]] auto matrix_features(ml::dtype dtype) noexcept
        -> std::optional<std::span<const gpu::vk::feature>>;
} // namespace rei::ml::vk
