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
#include "rei/ml/shape.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk::detail {
    struct table {
        std::unordered_map<std::string, vk::tuned_operation> choices{};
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
        auto(const detail::facts& facts, const ml::array& array)->std::vector<detail::candidate>>;

    [[nodiscard]] auto is_one_matrix(const ml::array& stack) -> bool;
    [[nodiscard]] auto operands_of(const ml::array& array) -> std::vector<ml::shape>;
    [[nodiscard]] auto operation_of(const ml::array& array) -> std::string;
    [[nodiscard]] auto candidates(const detail::facts& facts, const ml::array& array)
        -> std::vector<detail::candidate>;

    [[nodiscard]] auto hash_of(std::span<const std::uint32_t> words,
                               std::uint64_t before = detail::hash_of_nothing) noexcept -> std::uint64_t;
    [[nodiscard]] auto entry_of(const ml::array& array, const detail::candidate& candidate)
        -> std::expected<vk::tuned_operation, rei::error>;
    [[nodiscard]] auto table_of(const detail::facts& facts, const vk::tuning& tuning, std::string_view device)
        -> detail::table;
    [[nodiscard]] auto pick(const detail::facts& facts, const ml::array& array,
                            std::span<const detail::candidate> candidates) -> detail::choice;

    [[nodiscard]] auto verdict_on(std::span<const std::vector<double>> rounds, double margin)
        -> detail::verdict;
    [[nodiscard]] auto tune(const gpu::vk::device& device, std::span<const ml::array> arrays,
                            const vk::tune_options& options, const detail::candidate_source& candidates,
                            const detail::tuning_rules& rules)
        -> std::expected<vk::tuning_report, rei::error>;
} // namespace rei::ml::vk::detail
