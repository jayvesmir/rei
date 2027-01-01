#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "rei/core/error.hpp"

namespace rei::gpu::vk::detail {
    enum class shader_content {
        spirv,
        source,
        neither,
    };

    [[nodiscard]] auto read_file(const std::filesystem::path& file)
        -> std::expected<std::vector<std::byte>, rei::error>;
    auto content_of(std::span<const std::byte> data) noexcept -> detail::shader_content;
    [[nodiscard]] auto spirv_words(std::span<const std::byte> data)
        -> std::expected<std::vector<std::uint32_t>, rei::error>;
    [[nodiscard]] auto entry_points(std::span<const std::uint32_t> spirv)
        -> std::expected<std::vector<std::string>, rei::error>;
} // namespace rei::gpu::vk::detail
