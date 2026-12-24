#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "rei/ml/array.hpp"
#include "rei/ml/vk/detail/kernels.hpp"
#include "rei/ml/vk/tuning.hpp"

namespace rei::ml::vk::detail {
    struct table {
        std::unordered_map<std::string, detail::choice> choices{};
        std::vector<std::string> unused{};
    };

    [[nodiscard]] auto operation_of(const ml::array& array) -> std::string;
    [[nodiscard]] auto table_of(const vk::tuning& tuning, std::string_view device) -> detail::table;
    [[nodiscard]] auto pick(const detail::facts& facts, const ml::array& array,
                            std::span<const detail::candidate> candidates) -> detail::choice;
    [[nodiscard]] auto hash_of(std::span<const std::uint32_t> words) noexcept -> std::uint64_t;
} // namespace rei::ml::vk::detail
