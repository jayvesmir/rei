#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/formats/error_code.hpp"
#include "rei/ml/model.hpp"

namespace rei::formats::safetensors {
    struct parse_options {
        std::size_t max_header_size{100'000'000};
    };

    [[nodiscard]] auto parse(std::span<const std::byte> data, const safetensors::parse_options& options = {})
        -> std::expected<ml::model, rei::error>;
    [[nodiscard]] auto open(const std::filesystem::path& file, const safetensors::parse_options& options = {})
        -> std::expected<ml::model, rei::error>;

    [[nodiscard]] auto serialize(const ml::model& model) -> std::expected<std::vector<std::byte>, rei::error>;
    [[nodiscard]] auto save(const std::filesystem::path& file, const ml::model& model)
        -> std::expected<void, rei::error>;
} // namespace rei::formats::safetensors
