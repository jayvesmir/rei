#pragma once

#include <expected>
#include <filesystem>

#include "rei/core/error.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk {
    [[nodiscard]] auto open_tuning(const std::filesystem::path& file)
        -> std::expected<vk::tuning, rei::error>;
    [[nodiscard]] auto save_tuning(const std::filesystem::path& file, const vk::tuning& tuning)
        -> std::expected<void, rei::error>;
} // namespace rei::ml::vk
