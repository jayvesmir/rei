#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "rei/core/error.hpp"
#include "rei/gpu/vk/device.hpp"
#include "rei/ml/array.hpp"
#include "rei/ml/backend/gpu/facts.hpp"
#include "rei/ml/backend/gpu/kernels.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::backend::vk {
    struct table {
        std::unordered_map<std::string, backend::tuned_kernel> choices{};
        std::vector<std::string> unused{};
    };

    struct tuning_rules {
        double margin{0.03};
        std::chrono::microseconds longest_beside_plain{2500};
    };

    struct verdict {
        std::size_t chosen;
        double built_in_time;
        double chosen_time;
    };

    constexpr auto hash_of_nothing = std::uint64_t{0xCBF29CE484222325};

    using candidate_source = std::function<
        auto(const backend::facts& facts, const ml::array& array)->std::vector<backend::candidate>>;

    [[nodiscard]] auto hash_of(std::span<const std::uint32_t> words,
                               std::uint64_t before = vk::hash_of_nothing) noexcept -> std::uint64_t;
    [[nodiscard]] auto entry_of(const ml::array& array, const backend::candidate& candidate)
        -> std::expected<ml::vk::tuned_operation, rei::error>;
    [[nodiscard]] auto table_of(const backend::facts& facts, const ml::vk::tuning& tuning,
                                std::string_view device) -> vk::table;
    [[nodiscard]] auto verdict_on(std::span<const std::vector<double>> rounds, double margin) -> vk::verdict;
    [[nodiscard]] auto tune(const gpu::vk::device& device, std::span<const ml::array> arrays,
                            const ml::vk::tune_options& options, const vk::candidate_source& candidates,
                            const vk::tuning_rules& rules)
        -> std::expected<ml::vk::tuning_report, rei::error>;
} // namespace rei::ml::backend::vk
