#pragma once

#include <chrono>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/ml/array.hpp"

namespace rei::ml::vk {
    enum class preference : std::uint8_t { speed, accuracy, matrices, plain };

    struct tuned_operation {
        std::string operation;
        std::string kernel;
        std::uint32_t variant{};
        std::optional<std::uint32_t> lanes{};
        std::uint64_t shader{};
    };

    struct tuning {
        std::string device{};
        std::vector<vk::tuned_operation> operations{};
    };

    struct tune_options {
        std::chrono::seconds limit{60};
    };

    struct tuning_report {
        struct row {
            std::string operation;
            std::string built_in;
            std::string chosen;
            std::chrono::nanoseconds built_in_time;
            std::chrono::nanoseconds chosen_time;
        };

        vk::tuning tuning;
        std::vector<tuning_report::row> rows;
        std::vector<std::string> wrong;
        std::vector<std::string> not_reached;
    };

    [[nodiscard]] auto tune(const gpu::vk::device& device, std::initializer_list<ml::array> arrays,
                            const vk::tune_options& options = {})
        -> std::expected<vk::tuning_report, rei::error>;
    [[nodiscard]] auto tune(const gpu::vk::device& device, std::span<const ml::array> arrays,
                            const vk::tune_options& options = {})
        -> std::expected<vk::tuning_report, rei::error>;
} // namespace rei::ml::vk
